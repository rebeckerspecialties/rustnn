//! Rewrites of a converted program for a compiled file (`.mlmodelc`) on the Apple Neural Engine.
//!
//! From a file, Core ML gives the Neural Engine coarser approximations of some functions than for
//! the same program in memory. The CPU and the GPU evaluate them to float16 accuracy either way.

use std::collections::{HashMap, HashSet};

use prost::Message;

use super::{CoremlMlProgramConverter, mil_ops};
use crate::protos::coreml::mil_spec::{
    Argument, Block, DataType as MilType, NamedValueType, Operation as MilOperation, value_type,
};
use crate::protos::coreml::specification::{Model, model};

impl CoremlMlProgramConverter {
    /// The converted `program` with the functions replaced that the Neural Engine evaluates
    /// inaccurately from a file; `None` if it has none of them.
    pub(crate) fn rewrite_for_neural_engine_file(program: &[u8]) -> Option<Vec<u8>> {
        let name = mil_ops::SIGMOID.as_bytes();
        if !program.windows(name.len()).any(|window| window == name) {
            return None;
        }
        let mut converted = Model::decode(program).ok()?;
        let Some(model::Type::MlProgram(program)) = &mut converted.r#type else {
            return None;
        };
        let mut rewritten = false;
        for function in program.functions.values_mut() {
            let inputs: Vec<String> = function.inputs.iter().map(|i| i.name.clone()).collect();
            for block in function.block_specializations.values_mut() {
                rewritten |= expand_sigmoid(block, &inputs);
            }
        }
        rewritten.then(|| converted.encode_to_vec())
    }
}

/// Replace every float16 `sigmoid`, also those of a GRU or an LSTM, by `1 / (1 + exp(-x))`.
///
/// From a file, the Neural Engine of an M4 Max (macOS 27.3.1) returns `sigmoid` up to 3.4e-3 off,
/// and Core ML runs `x * sigmoid(x)` as a SiLU that is up to 1.5e-2 off: 5% at `x = 0.5`. `exp` and
/// the division are within 1e-3, and Core ML does not recognize a SiLU in them. In memory both
/// forms are accurate, and `sigmoid` is faster.
///
/// Below -11.09, `exp(-x)` overflows float16 and the quotient is 0, as the Neural Engine's
/// `sigmoid` is there. The exact value is below 1.6e-5.
fn expand_sigmoid(block: &mut Block, inputs: &[String]) -> bool {
    if !block.operations.iter().any(is_float16_sigmoid) {
        return false;
    }
    let mut names: HashSet<String> = block
        .operations
        .iter()
        .flat_map(|operation| operation.outputs.iter().map(|output| output.name.clone()))
        .chain(inputs.iter().cloned())
        .collect();
    let mut operations = Vec::with_capacity(block.operations.len() + 8);
    for mut sigmoid in std::mem::take(&mut block.operations) {
        if !is_float16_sigmoid(&sigmoid) {
            operations.push(sigmoid);
            continue;
        }
        let output = sigmoid.outputs.remove(0);
        let x = sigmoid.inputs.remove("x").expect("sigmoid has an input x");
        let mut emit = |mil_op: &str, suffix: &str, x: Argument, y: Option<Argument>| {
            let mut name = format!("{}_{suffix}", output.name);
            while !names.insert(name.clone()) {
                name.push('_');
            }
            let value = NamedValueType {
                name: name.clone(),
                r#type: output.r#type.clone(),
            };
            operations.push(operation(mil_op, x, y, value));
            CoremlMlProgramConverter::create_name_argument(name)
        };
        let scalar = CoremlMlProgramConverter::create_immediate_float16;
        let negative = emit(mil_ops::MUL, "negative", x, Some(scalar(-1.0)));
        let exp = emit(mil_ops::EXP, "exp", negative, None);
        let divisor = emit(mil_ops::ADD, "divisor", exp, Some(scalar(1.0)));
        operations.push(operation(mil_ops::DIV, scalar(1.0), Some(divisor), output));
    }
    block.operations = operations;
    true
}

fn operation(
    mil_op: &str,
    x: Argument,
    y: Option<Argument>,
    output: NamedValueType,
) -> MilOperation {
    let inputs: HashMap<String, Argument> = std::iter::once(("x".to_string(), x))
        .chain(y.map(|y| ("y".to_string(), y)))
        .collect();
    CoremlMlProgramConverter::create_mil_operation(mil_op, inputs, vec![output])
}

fn is_float16_sigmoid(operation: &MilOperation) -> bool {
    operation.r#type == mil_ops::SIGMOID
        && operation.outputs.first().is_some_and(|output| {
            matches!(
                output.r#type.as_ref().and_then(|value| value.r#type.as_ref()),
                Some(value_type::Type::TensorType(tensor))
                    if tensor.data_type == MilType::Float16 as i32
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::converters::GraphConverter;
    use crate::graph::{DataType, Dimension, GraphInfo, Operand, OperandDescriptor, OperandKind};
    use crate::mlcontextoptions::CoremlFloat16Precision;
    use crate::operators::Operation;

    fn operand(name: &str, kind: OperandKind, data_type: DataType, shape: &[u32]) -> Operand {
        Operand {
            kind,
            descriptor: OperandDescriptor {
                data_type,
                shape: shape.iter().map(|&d| Dimension::Static(d)).collect(),
                pending_permutation: vec![],
            },
            name: Some(name.into()),
        }
    }

    /// `y = x * sigmoid(x)`, where `x` and another value already have names the rewrite would choose.
    fn silu(data_type: DataType) -> GraphInfo {
        let value = |name, kind| operand(name, kind, data_type, &[2, 3]);
        GraphInfo {
            operands: vec![
                value("s_negative", OperandKind::Input),
                value("s_exp", OperandKind::Intermediate),
                value("s", OperandKind::Intermediate),
                value("y", OperandKind::Output),
            ],
            input_operands: vec![0],
            output_operands: vec![3],
            operations: vec![
                Operation::Abs {
                    input: 0,
                    options: None,
                    outputs: vec![1],
                },
                Operation::Sigmoid {
                    input: 1,
                    options: None,
                    outputs: vec![2],
                },
                Operation::Mul {
                    a: 1,
                    b: 2,
                    options: None,
                    outputs: vec![3],
                },
            ],
            ..Default::default()
        }
    }

    fn gru_cell(data_type: DataType) -> GraphInfo {
        let input = |name, shape: &[u32]| operand(name, OperandKind::Input, data_type, shape);
        GraphInfo {
            operands: vec![
                input("x", &[1, 4]),
                input("weight", &[6, 4]),
                input("recurrent", &[6, 2]),
                input("hidden", &[1, 2]),
                operand("y", OperandKind::Output, data_type, &[1, 2]),
            ],
            input_operands: vec![0, 1, 2, 3],
            output_operands: vec![4],
            operations: vec![Operation::GruCell {
                input: 0,
                weight: 1,
                recurrence: 2,
                hidden_state: 3,
                hidden_size: 2,
                options: None,
                outputs: vec![4],
            }],
            ..Default::default()
        }
    }

    fn convert(graph: &GraphInfo) -> Vec<u8> {
        CoremlMlProgramConverter.convert(graph).unwrap().data
    }

    fn operations(program: &[u8]) -> Vec<MilOperation> {
        let model = Model::decode(program).unwrap();
        let Some(model::Type::MlProgram(program)) = model.r#type else {
            panic!("expected one program");
        };
        let function = &program.functions["main"];
        function.block_specializations[&function.opset]
            .operations
            .clone()
    }

    fn count(operations: &[MilOperation], mil_op: &str) -> usize {
        operations.iter().filter(|o| o.r#type == mil_op).count()
    }

    #[test]
    fn every_float16_sigmoid_is_replaced() {
        for (graph, sigmoids) in [
            (silu(DataType::Float16), 1),
            (gru_cell(DataType::Float16), 2),
        ] {
            let program = convert(&graph);
            let plain = operations(&program);
            assert_eq!(count(&plain, "sigmoid"), sigmoids);
            let program =
                CoremlMlProgramConverter::rewrite_for_neural_engine_file(&program).unwrap();
            let rewritten = operations(&program);
            assert_eq!(count(&rewritten, "sigmoid"), 0);
            assert_eq!(count(&rewritten, "exp"), sigmoids);
            assert_eq!(rewritten.len(), plain.len() + 3 * sigmoids);

            // One producer per name, and every consumer after it.
            let mut produced: HashSet<&str> = graph
                .input_operands
                .iter()
                .map(|&id| graph.operands[id as usize].name.as_deref().unwrap())
                .collect();
            for operation in &rewritten {
                for binding in operation.inputs.values().flat_map(|a| &a.arguments) {
                    use crate::protos::coreml::mil_spec::argument::binding::Binding;
                    if let Some(Binding::Name(name)) = &binding.binding {
                        assert!(produced.contains(name.as_str()), "{name} is not produced");
                    }
                }
                for output in &operation.outputs {
                    assert!(produced.insert(&output.name), "{} twice", output.name);
                }
            }
        }
    }

    #[test]
    fn programs_without_a_float16_sigmoid_are_left_alone() {
        let rewrite = CoremlMlProgramConverter::rewrite_for_neural_engine_file;
        assert_eq!(rewrite(&convert(&silu(DataType::Float32))), None);
        // The exact lowering evaluates it in float32, which the Neural Engine does not run.
        let exact = CoremlMlProgramConverter
            .convert_with_float16_precision(&silu(DataType::Float16), CoremlFloat16Precision::Exact)
            .unwrap();
        assert_eq!(rewrite(&exact.data), None);
        let rewritten = rewrite(&convert(&silu(DataType::Float16))).unwrap();
        assert_eq!(rewrite(&rewritten), None);
    }
}
