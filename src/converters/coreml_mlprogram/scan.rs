//! `scan` as a MIL `while_loop`.

use super::*;
use crate::graph::OperandDescriptor;
use crate::protos::coreml::mil_spec::{DataType as MilType, value};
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

/// Number of steps of a scan over `sequences`.
fn scan_steps(graph: &GraphInfo, sequences: &[u32]) -> Option<u32> {
    let descriptor = &graph.operand(*sequences.first()?)?.descriptor;
    descriptor.static_or_max_shape().first().copied()
}

/// Steps that one iteration of the loop does.
///
/// Core ML copies the loop variables and the tensors that the body reads from outside in every
/// iteration (macOS 27.3.1), so with one step per iteration the time per step grows with the
/// number of steps. Fewer iterations with more steps each spread that cost, and the unrolled
/// steps themselves run faster. Copies fall and the program grows with the block, which balances
/// near the square root of the number of steps.
fn steps_per_iteration(steps: u32, body: &crate::scan::ScanBody) -> u32 {
    let scans = |operation: &Operation| matches!(operation, Operation::Scan { .. });
    if body.graph.operations.iter().any(scans) {
        return 1; // An inner loop would be repeated in every step of the block.
    }
    let wanted = steps.isqrt().max(8);
    let divides = |rows: &u32| steps.is_multiple_of(*rows);
    let larger = (wanted..=64.min(steps)).find(divides);
    larger
        .or_else(|| (1..=wanted.min(steps)).rev().find(divides))
        .unwrap_or(1)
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
    fn vector(name: String, data_type: MilType, size: u32) -> NamedValueType {
        let size = [GraphDimension::Static(size)];
        Self::create_named_value_type(name, data_type as i32, &size, false)
    }

    /// Emits `operation` as a `while_loop` around its converted body.
    ///
    /// The loop variables are the number of steps done, the states and the stacked outputs, which
    /// start as zeros. An iteration does [`steps_per_iteration`] steps: it gathers their rows from
    /// the sequences and scatters their rows into the outputs. Sequences and captures do not
    /// change, so the body reads the outer values.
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
        let local = |name: &str| format!("{prefix}{name}");
        let steps = scan_steps(graph, sequences).ok_or_else(|| failed("no number of steps"))?;
        let rows = steps_per_iteration(steps, body);
        let crate::scan::Block {
            graph: step,
            outputs: step_results,
            results,
        } = crate::scan::block(graph, [states, sequences, captures], body, rows)?;
        let (final_states, stacks) = outputs.split_at(states.len());
        let (next_states, step_outputs) = step_results.split_at(states.len());
        let stacked = &results[states.len()..];

        let entering = states.iter().chain(sequences).chain(captures);
        let entering: Vec<_> = entering
            .map(|&id| Self::output_name_for_operand(graph, id, overrides))
            .collect();
        let (initial, rest) = entering.split_at(states.len());
        let (whole, captured) = rest.split_at(sequences.len());

        // Convert the steps of one iteration as a model and take its main block.
        let converted = self.convert_with_carried_state(&step, Default::default(), &[])?;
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
                "the body needs several Core ML programs; set RustNNOptions::scan_form to Unrolled",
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
            let logical = logical_operand_name(&step, id);
            let encoded = || coreml_names::encode(&logical).into_owned();
            aliases.get(&logical).cloned().unwrap_or_else(encoded)
        };
        let (looped, capture_inputs) = step.input_operands.split_at(states.len() + sequences.len());
        let (state_inputs, slices) = looped.split_at(states.len());
        let outer: HashMap<String, String> = capture_inputs
            .iter()
            .map(|&id| physical(id))
            .zip(captured.iter().cloned())
            .collect();
        rename_values(&mut step_block, &|name| {
            outer.get(name).cloned().unwrap_or_else(|| local(name))
        });
        let typed = |name: String, descriptor: &OperandDescriptor| -> Result<_, GraphError> {
            let data_type = Self::graph_value_mil_type(&descriptor.data_type)?;
            Ok(Self::create_named_value_type(
                name,
                data_type,
                &descriptor.shape,
                true,
            ))
        };
        let name_argument = |name: &str| Self::create_name_argument(name.to_string());

        // The variables at the start of an iteration, and what the loop starts from.
        let done = local("done");
        let mut variables = vec![Self::vector(done.clone(), MilType::Int32, 1)];
        for &id in state_inputs {
            let descriptor = &step.operands[id as usize].descriptor;
            variables.push(typed(local(&physical(id)), descriptor)?);
        }
        let mut loop_vars = vec![Self::emit_int32_const(block, &[0], &[1], local("none"))];
        loop_vars.extend_from_slice(initial);
        for (position, descriptor) in stacked.iter().enumerate() {
            let value = match descriptor.data_type {
                DataType::Float32 => Self::create_immediate_float(0.0),
                DataType::Float16 => Self::create_immediate_float16(0.0),
                _ => Self::create_int_argument(0),
            };
            let shape = Self::create_immediate_int_array(&descriptor.static_or_max_shape());
            let inputs =
                HashMap::from([("shape".to_string(), shape), ("value".to_string(), value)]);
            let name = local(&format!("zeros_{position}"));
            let output = typed(name.clone(), descriptor)?;
            block
                .operations
                .push(Self::create_mil_operation("fill", inputs, vec![output]));
            loop_vars.push(name);
            variables.push(typed(local(&format!("stack_{position}")), descriptor)?);
        }

        // Read the rows of this iteration. The indices are in bounds by construction, so they
        // need none of the clamping that a WebNN `gather` gets.
        let row_numbers = local("rows");
        let numbers = (0..rows as i32).collect();
        let inputs = HashMap::from([
            ("x".to_string(), name_argument(&done)),
            ("y".to_string(), Self::create_int_array_argument(numbers)),
        ]);
        let output = Self::vector(row_numbers.clone(), MilType::Int32, rows);
        let mut operations = vec![Self::create_mil_operation(
            mil_ops::ADD,
            inputs,
            vec![output],
        )];
        for (&id, whole) in slices.iter().zip(whole) {
            let inputs = HashMap::from([
                ("x".to_string(), name_argument(whole)),
                ("indices".to_string(), name_argument(&row_numbers)),
                ("axis".to_string(), Self::create_int_argument(0)),
                ("batch_dims".to_string(), Self::create_int_argument(0)),
                (
                    "validate_indices".to_string(),
                    Self::create_immediate_bool(false),
                ),
            ]);
            let descriptor = &step.operands[id as usize].descriptor;
            let output = typed(local(&physical(id)), descriptor)?;
            operations.push(Self::create_mil_operation(
                mil_ops::GATHER,
                inputs,
                vec![output],
            ));
        }
        operations.append(&mut step_block.operations);

        // Write the rows and count the steps.
        let next = local("next");
        let inputs = HashMap::from([
            ("x".to_string(), name_argument(&done)),
            (
                "y".to_string(),
                Self::create_int_array_argument(vec![rows as i32]),
            ),
        ]);
        let output = Self::vector(next.clone(), MilType::Int32, 1);
        operations.push(Self::create_mil_operation(
            mil_ops::ADD,
            inputs,
            vec![output],
        ));
        let mut returned = vec![next];
        returned.extend(next_states.iter().map(|&id| local(&physical(id))));
        if !stacked.is_empty() {
            let inputs = HashMap::from([
                ("x".to_string(), name_argument(&row_numbers)),
                (
                    "shape".to_string(),
                    Self::create_immediate_int_array(&[rows, 1]),
                ),
            ]);
            let int32 = MilType::Int32 as i32;
            let output = Self::value_type_for_static_shape(local("targets"), int32, &[rows, 1]);
            operations.push(Self::create_mil_operation(
                mil_ops::RESHAPE,
                inputs,
                vec![output],
            ));
        }
        for (position, (&id, descriptor)) in step_outputs.iter().zip(stacked).enumerate() {
            let inputs = HashMap::from([
                (
                    "data".to_string(),
                    Self::create_name_argument(local(&format!("stack_{position}"))),
                ),
                (
                    "indices".to_string(),
                    Self::create_name_argument(local("targets")),
                ),
                (
                    "updates".to_string(),
                    Self::create_name_argument(local(&physical(id))),
                ),
                ("mode".to_string(), Self::create_immediate_string("update")),
                (
                    "validate_indices".to_string(),
                    Self::create_immediate_bool(false),
                ),
            ]);
            let written = local(&format!("written_{position}"));
            let output = typed(written.clone(), descriptor)?;
            operations.push(Self::create_mil_operation(
                mil_ops::SCATTER_ND,
                inputs,
                vec![output],
            ));
            returned.push(written);
        }
        step_block.inputs = variables;
        step_block.operations = operations;
        step_block.outputs = returned;

        // The condition has its own names for the loop variables.
        let mut condition = Block {
            inputs: step_block.inputs.clone(),
            ..Default::default()
        };
        for input in &mut condition.inputs {
            input.name.push_str("_tested");
        }
        let scalar = |name: &str, data_type: MilType| {
            Self::create_named_value_type(local(name), data_type as i32, &[], false)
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

        let mut results = vec![Self::vector(local("all"), MilType::Int32, 1)];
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
    fn an_iteration_does_about_the_square_root_of_the_steps() {
        let graph = graph(MLOperandDataType::Float32);
        let scan = graph
            .operations
            .iter()
            .find_map(|operation| match operation {
                Operation::Scan { body, .. } => Some(body.as_ref()),
                _ => None,
            });
        let mut body = scan.unwrap().clone();
        for (steps, rows) in [
            (1, 1),
            (3, 3),
            (16, 8),
            (37, 37),
            (64, 8),
            (256, 16),
            (1000, 40),
            (1021, 1), // A prime above the largest block.
            (1024, 32),
            (4096, 64),
        ] {
            assert_eq!(steps_per_iteration(steps, &body), rows, "{steps} steps");
        }
        body.graph.operations.extend(graph.operations);
        assert_eq!(steps_per_iteration(1024, &body), 1);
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
