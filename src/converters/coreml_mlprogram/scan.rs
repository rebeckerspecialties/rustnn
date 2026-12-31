//! `scan` as a MIL `while_loop`.

use super::*;
use crate::protos::coreml::mil_spec::{DataType as MilType, Value, value};
use crate::protos::coreml::specification::model;

fn failed(reason: impl std::fmt::Display) -> GraphError {
    GraphError::ConversionFailed {
        format: "coreml_mlprogram".to_string(),
        reason: format!("scan: {reason}"),
    }
}

/// Whether every `scan` of `graph` lowers to a `while_loop`; the converter unrolls the others.
///
/// The body is converted like a model of its own, so its inputs and outputs need a data type
/// that a Core ML model exposes unchanged. This converter declares rank-0 values as `[1]` where
/// MIL infers rank 0, which a loop variable does not forgive, so what a step carries, slices or
/// returns needs a rank. The exact float16 lowering splits a graph into several programs, which
/// a loop cannot hold.
pub(super) fn has_loop(graph: &GraphInfo, exact_float16: bool) -> bool {
    let half = |graph: &GraphInfo| {
        let mut operands = graph.operands.iter();
        operands.any(|operand| operand.descriptor.data_type == DataType::Float16)
    };
    graph.operations.iter().all(|operation| {
        let Operation::Scan { captures, body, .. } = operation else {
            return true;
        };
        let inputs = &body.graph.input_operands;
        let looped = inputs.len().saturating_sub(captures.len());
        let mut values = inputs.iter().chain(&body.outputs).enumerate();
        let plain = values.all(|(position, &id)| {
            let captured = (looped..inputs.len()).contains(&position);
            body.graph.operand(id).is_some_and(|operand| {
                let data_type = matches!(
                    operand.descriptor.data_type,
                    DataType::Float32 | DataType::Float16 | DataType::Int32
                );
                data_type && (captured || !operand.descriptor.shape.is_empty())
            })
        });
        plain && !(exact_float16 && half(&body.graph))
    })
}

/// Applies `rename` to every value that `block` defines or reads, nested blocks included.
pub(super) fn rename_values(block: &mut Block, rename: &dyn Fn(&str) -> String) {
    for value in &mut block.inputs {
        value.name = rename(&value.name);
    }
    for operation in &mut block.operations {
        for output in &mut operation.outputs {
            output.name = rename(&output.name);
        }
        for argument in operation.inputs.values_mut() {
            for binding in &mut argument.arguments {
                if let Some(Binding::Name(name)) = &mut binding.binding {
                    *name = rename(name);
                }
            }
        }
        for nested in &mut operation.blocks {
            rename_values(nested, rename);
        }
    }
    for name in &mut block.outputs {
        *name = rename(name);
    }
}

/// Copies the weights that `block` reads from the weight file `from` into `to`.
fn move_weights(
    block: &mut Block,
    from: &[u8],
    to: &mut super::super::WeightFileBuilder,
    moved: &mut HashMap<u64, u64>,
) -> Result<(), GraphError> {
    for operation in &mut block.operations {
        let arguments = operation.inputs.values_mut();
        let bindings = arguments.flat_map(|argument| &mut argument.arguments);
        let values = bindings.filter_map(|binding| match &mut binding.binding {
            Some(Binding::Value(value)) => Some(value),
            _ => None,
        });
        for value in operation.attributes.values_mut().chain(values) {
            let Some(value::Value::BlobFileValue(blob)) = &mut value.value else {
                continue;
            };
            if let Some(&offset) = moved.get(&blob.offset) {
                blob.offset = offset;
                continue;
            }
            let (data_type, data) = super::super::weight_file_builder::entry(from, blob.offset)
                .ok_or_else(|| failed("the body reads a weight that does not exist"))?;
            let offset = to.append_weight(data_type, data);
            moved.insert(blob.offset, offset);
            blob.offset = offset;
        }
        for nested in &mut operation.blocks {
            move_weights(nested, from, to, moved)?;
        }
    }
    Ok(())
}

impl CoremlMlProgramConverter {
    fn vector(name: String, data_type: MilType, shape: &[GraphDimension]) -> NamedValueType {
        Self::create_named_value_type(name, data_type as i32, shape, true)
    }

    /// Emits `operation` as a `while_loop` over the counted form of its body.
    ///
    /// The loop variables are the step counter, the states and the stacked outputs, which start
    /// as zeros and get one row per step. Sequences and captures do not change, so the body
    /// reads the outer values.
    pub(super) fn emit_scan(
        &self,
        graph: &LoweringGraph<'_>,
        operation: &Operation,
        overrides: &HashMap<u32, String>,
        weights: &mut super::super::WeightFileBuilder,
        block: &mut Block,
    ) -> Result<(), GraphError> {
        let Operation::Scan {
            states,
            sequences,
            captures,
            body,
            outputs,
            ..
        } = operation
        else {
            return Err(failed("expected a scan operation"));
        };
        let prefix = format!(
            "rustnn_scan_{}_",
            outputs.first().ok_or_else(|| failed("no outputs"))?
        );
        let (steps, counted) =
            crate::scan::counted_body(graph, [states, sequences, captures], body)?;
        let step = &counted.graph;
        let (final_states, stacks) = outputs.split_at(states.len());

        let entering = states.iter().chain(sequences).chain(captures);
        let entering: Vec<_> = entering
            .map(|&id| Self::output_name_for_operand(graph, id, overrides))
            .collect();
        let (initial, outer) = entering.split_at(states.len());

        let counter = format!("{prefix}first");
        let Some(Binding::Value(zero)) = Self::create_int_array_argument(vec![0])
            .arguments
            .pop()
            .and_then(|argument| argument.binding)
        else {
            return Err(failed("no counter"));
        };
        block.operations.push(MilOperation {
            r#type: "const".to_string(),
            outputs: vec![Self::vector(counter.clone(), MilType::Int32, &[])],
            attributes: HashMap::<String, Value>::from([("val".to_string(), zero)]),
            ..Default::default()
        });
        let mut loop_vars = vec![counter];
        loop_vars.extend_from_slice(initial);
        for (position, &id) in stacks.iter().enumerate() {
            let descriptor = &graph
                .operand(id)
                .ok_or_else(|| failed("missing output"))?
                .descriptor;
            let name = format!("{prefix}zeros_{position}");
            let value = match descriptor.data_type {
                DataType::Float32 => Self::create_immediate_float(0.0),
                DataType::Float16 => Self::create_immediate_float16(0.0),
                _ => Self::create_int_argument(0),
            };
            let inputs = HashMap::from([
                (
                    "shape".to_string(),
                    Self::create_immediate_int_array(&descriptor.static_or_max_shape()),
                ),
                ("value".to_string(), value),
            ]);
            let data_type = Self::graph_value_mil_type(&descriptor.data_type)?;
            let output =
                Self::create_named_value_type(name.clone(), data_type, &descriptor.shape, true);
            block
                .operations
                .push(Self::create_mil_operation("fill", inputs, vec![output]));
            loop_vars.push(name);
        }

        // Convert the counted body as a model and take its main block.
        let converted = self.convert_with_carried_state(step, Default::default(), &[])?;
        let model = Model::decode(converted.data.as_slice()).map_err(failed)?;
        let metadata = model
            .description
            .and_then(|description| description.metadata);
        let aliases: HashMap<String, String> = metadata
            .and_then(|metadata| {
                let aliases = metadata.user_defined.get(OUTPUT_ALIASES_METADATA_KEY);
                aliases.map(|aliases| serde_json::from_str(aliases))
            })
            .transpose()
            .map_err(failed)?
            .unwrap_or_default();
        let Some(model::Type::MlProgram(mut program)) = model.r#type else {
            return Err(failed(
                "the body needs several Core ML programs; set RustNNOptions::unroll_scan",
            ));
        };
        let mut step_block = program
            .functions
            .remove("main")
            .and_then(|mut main| main.block_specializations.remove(&main.opset))
            .ok_or_else(|| failed("the converted body has no main block"))?;
        move_weights(
            &mut step_block,
            converted.weights_data.as_deref().unwrap_or_default(),
            weights,
            &mut HashMap::new(),
        )?;

        let physical = |id: u32| {
            let logical = logical_operand_name(step, id);
            let encoded = || coreml_names::encode(&logical).into_owned();
            aliases.get(&logical).cloned().unwrap_or_else(encoded)
        };
        let (variables, constant) = step.input_operands.split_at(loop_vars.len());
        let outer: HashMap<String, String> = constant
            .iter()
            .map(|&id| physical(id))
            .zip(outer.iter().cloned())
            .collect();
        step_block.inputs = variables
            .iter()
            .map(|&id| {
                let descriptor = &step.operands[id as usize].descriptor;
                Ok(Self::create_named_value_type(
                    physical(id),
                    Self::graph_value_mil_type(&descriptor.data_type)?,
                    &descriptor.shape,
                    true,
                ))
            })
            .collect::<Result<_, GraphError>>()?;
        step_block.outputs = counted.outputs.iter().map(|&id| physical(id)).collect();
        rename_values(&mut step_block, &|name| {
            let inner = || format!("{prefix}{name}");
            outer.get(name).cloned().unwrap_or_else(inner)
        });

        // The condition has its own names for the loop variables.
        let mut condition = Block {
            inputs: step_block.inputs.clone(),
            ..Default::default()
        };
        for input in &mut condition.inputs {
            input.name.push_str("_tested");
        }
        let scalar = |name: &str, data_type: MilType| {
            let name = format!("{prefix}{name}");
            Self::create_named_value_type(name, data_type as i32, &[], false)
        };
        let (index, more) = (
            scalar("index", MilType::Int32),
            scalar("more", MilType::Bool),
        );
        let squeeze = HashMap::from([
            (
                "x".to_string(),
                Self::create_name_argument(condition.inputs[0].name.clone()),
            ),
            ("axes".to_string(), Self::create_immediate_int_array(&[0])),
        ]);
        let less = HashMap::from([
            (
                "x".to_string(),
                Self::create_name_argument(index.name.clone()),
            ),
            ("y".to_string(), Self::create_int_argument(steps as i32)),
        ]);
        condition.outputs = vec![more.name.clone()];
        condition.operations = vec![
            Self::create_mil_operation(mil_ops::SQUEEZE, squeeze, vec![index]),
            Self::create_mil_operation(mil_ops::LESS, less, vec![more]),
        ];

        let mut results = vec![Self::vector(format!("{prefix}last"), MilType::Int32, &[])];
        for &id in final_states.iter().chain(stacks) {
            results.push(Self::create_output_value(graph, id, overrides)?.1);
        }
        let inputs = HashMap::from([(
            "loop_vars".to_string(),
            Self::create_argument_tuple(&loop_vars),
        )]);
        block.operations.push(MilOperation {
            blocks: vec![condition, step_block],
            ..Self::create_mil_operation("while_loop", inputs, results)
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::converters::GraphConverter;
    use crate::mlcontext::{MLNamedOperands, MLOperandDescriptor};
    use crate::mlgraphbuilder::{MLGraphBuilder, MLScanOutputs};

    /// `state = state W + x[t] + bias`. The captured bias is a copy that coincides with another
    /// output, so the converter replaces its name.
    fn graph(data_type: MLOperandDataType) -> GraphInfo {
        let mut builder = MLGraphBuilder::new_uncompiled();
        let descriptor = |shape: &[u64]| MLOperandDescriptor::new(data_type, shape.to_vec());
        let x = builder.input("x", &descriptor(&[3, 1, 8])).unwrap();
        let state = builder.input("s", &descriptor(&[1, 8])).unwrap();
        let bias = builder.input("bias", &descriptor(&[1, 8])).unwrap();
        let first = builder.identity(bias).unwrap();
        let second = builder.identity(bias).unwrap();
        let scanned = builder
            .scan(&[state], &[x], &[second], |body, at| {
                let weight = descriptor(&[8, 8]);
                let bytes = vec![1; weight.rustnn_required_bytes()];
                let weight = body.constant_from_bytes(&weight, bytes)?;
                let next = body.matmul(at.states[0], weight)?;
                let next = body.add(next, at.slices[0])?;
                let next = body.add(next, at.captures[0])?;
                Ok(MLScanOutputs {
                    states: vec![next],
                    outputs: vec![next],
                })
            })
            .unwrap();
        let outputs = MLNamedOperands::from([
            ("first", first),
            ("second", second),
            ("final", scanned.states[0]),
            ("stacked", scanned.outputs[0]),
        ]);
        builder.finish_graph_info(&outputs).unwrap()
    }

    fn main_block(converted: &super::super::super::ConvertedGraph) -> (Vec<String>, Block) {
        let model = Model::decode(converted.data.as_slice()).unwrap();
        let Some(model::Type::MlProgram(mut program)) = model.r#type else {
            panic!("expected an ML program");
        };
        let mut main = program.functions.remove("main").unwrap();
        let inputs = main.inputs.iter().map(|input| input.name.clone()).collect();
        let block = main.block_specializations.remove(&main.opset).unwrap();
        (inputs, block)
    }

    /// Every value is defined once, before its use, and visible where it is read.
    fn check_names(block: &Block, visible: &mut HashSet<String>) {
        let define = |visible: &mut HashSet<String>, name: &str| {
            assert!(visible.insert(name.to_string()), "{name} is defined twice");
        };
        for input in &block.inputs {
            define(visible, &input.name);
        }
        for operation in &block.operations {
            for argument in operation.inputs.values() {
                for binding in &argument.arguments {
                    if let Some(Binding::Name(name)) = &binding.binding {
                        assert!(visible.contains(name), "{name} is not visible");
                    }
                }
            }
            for nested in &operation.blocks {
                check_names(nested, &mut visible.clone());
            }
            for output in &operation.outputs {
                define(visible, &output.name);
            }
        }
        for name in &block.outputs {
            assert!(visible.contains(name), "{name} is not visible");
        }
    }

    #[test]
    fn a_scan_lowers_to_one_while_loop() {
        for data_type in [MLOperandDataType::Float32, MLOperandDataType::Float16] {
            let converted = CoremlMlProgramConverter.convert(&graph(data_type)).unwrap();
            let (inputs, block) = main_block(&converted);
            check_names(&block, &mut inputs.into_iter().collect());
            let loops: Vec<_> = block
                .operations
                .iter()
                .filter(|o| !o.blocks.is_empty())
                .collect();
            let [operation] = loops[..] else {
                panic!("{} loops", loops.len());
            };
            assert_eq!(operation.r#type, "while_loop");
            // The counter, the state and the stacked output.
            assert_eq!(operation.inputs["loop_vars"].arguments.len(), 3);
            let types = |values: &[NamedValueType]| -> Vec<_> {
                values.iter().map(|value| value.r#type.clone()).collect()
            };
            for nested in &operation.blocks {
                assert_eq!(types(&nested.inputs), types(&operation.outputs));
            }

            // The weight of the body is in the weight file of the model.
            let mut weights = Vec::new();
            for operation in &operation.blocks[1].operations {
                if let Some(value::Value::BlobFileValue(blob)) = operation
                    .attributes
                    .get("val")
                    .and_then(|v| v.value.as_ref())
                {
                    let file = converted.weights_data.as_deref().unwrap();
                    let (_, data) =
                        super::super::super::weight_file_builder::entry(file, blob.offset).unwrap();
                    weights.push(data.to_vec());
                }
            }
            assert_eq!(
                weights,
                [vec![1; 64 * data_type.rustnn_element_size_bits() / 8]]
            );

            #[cfg(feature = "coreml-export")]
            {
                let text = mlmodelc_export::compile_to_text(&converted.data).unwrap();
                assert!(text.mil_text.contains("while_loop("), "{}", text.mil_text);
            }
        }
    }

    #[test]
    fn a_loop_that_core_ml_cannot_hold_is_unrolled() {
        let count_loops = |graph: &GraphInfo, precision| {
            let converted = CoremlMlProgramConverter
                .convert_with_float16_precision(graph, precision)
                .unwrap();
            let Some(model::Type::MlProgram(_)) =
                Model::decode(converted.data.as_slice()).unwrap().r#type
            else {
                return 0; // A pipeline: the exact float16 lowering, which has no loop.
            };
            let (_, block) = main_block(&converted);
            block
                .operations
                .iter()
                .filter(|o| !o.blocks.is_empty())
                .count()
        };
        use crate::mlcontextoptions::CoremlFloat16Precision::{Exact, Native};
        let (single, half) = (
            graph(MLOperandDataType::Float32),
            graph(MLOperandDataType::Float16),
        );
        assert_eq!(count_loops(&single, Exact), 1);
        assert_eq!(count_loops(&half, Native), 1);
        assert_eq!(count_loops(&half, Exact), 0);

        // The first body operand is the state, the last input the captured bias.
        let with = |operand: usize, change: &dyn Fn(&mut crate::graph::OperandDescriptor)| {
            let mut graph = single.clone();
            for operation in &mut graph.operations {
                if let Operation::Scan { body, .. } = operation {
                    change(&mut body.graph.operands[operand].descriptor);
                }
            }
            has_loop(&graph, false)
        };
        assert!(has_loop(&single, false));
        assert!(!with(0, &|state| state.data_type = DataType::Uint8));
        assert!(!with(0, &|state| state.shape.clear()));
        assert!(with(2, &|bias| bias.shape.clear()));
    }
}
