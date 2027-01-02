//! Rewrites of a converted program for the Apple Neural Engine.
//!
//! The Neural Engine evaluates some functions by coarse approximations. The CPU and the GPU evaluate
//! them to float16 accuracy.

use std::collections::{HashMap, HashSet};

use prost::Message;

use super::{CoremlMlProgramConverter, mil_ops};
use crate::protos::coreml::mil_spec::{
    Argument, Block, DataType as MilType, NamedValueType, Operation as MilOperation,
    argument::binding::Binding, tensor_value, value, value_type,
};
use crate::protos::coreml::specification::{Model, model};

impl CoremlMlProgramConverter {
    /// The converted `program` with the functions replaced that the Neural Engine evaluates
    /// inaccurately; `None` if it has none of them.
    ///
    /// Every float16 `sigmoid`, `gelu`, `elu` and `softplus` becomes operations the Neural Engine
    /// evaluates accurately, also where the converter wrote it for a GRU or an LSTM. The results are
    /// then within the tolerances of the WebNN conformance tests for every float16 input. Core ML's
    /// own functions are not, on an M4 Max (macOS 27.3.1) as on an iPhone 12: `gelu` even has the
    /// wrong sign for small inputs, and from a compiled file `softplus` returns 0 for large ones.
    /// From a file, Core ML also runs `x * sigmoid(x)` as a SiLU that is 5% off at `x = 0.5`, and it
    /// does not recognize one in the replacement.
    pub(crate) fn rewrite_for_neural_engine(program: &[u8]) -> Option<Vec<u8>> {
        let names = [
            mil_ops::SIGMOID,
            mil_ops::GELU,
            mil_ops::ELU,
            mil_ops::SOFTPLUS,
        ];
        if !names.iter().any(|name| {
            let mut windows = program.windows(name.len());
            windows.any(|window| window == name.as_bytes())
        }) {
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
                rewritten |= replace_functions(block, &inputs);
            }
        }
        rewritten.then(|| converted.encode_to_vec())
    }
}

/// A function of one float16 tensor that is replaced.
enum Function {
    Sigmoid,
    Gelu,
    Elu { alpha: f32 },
    Softplus,
}

impl Function {
    fn of(operation: &MilOperation) -> Option<Self> {
        let float16 = operation.outputs.first().is_some_and(|output| {
            matches!(
                output.r#type.as_ref().and_then(|value| value.r#type.as_ref()),
                Some(value_type::Type::TensorType(tensor))
                    if tensor.data_type == MilType::Float16 as i32
            )
        });
        if !float16 {
            return None;
        }
        match operation.r#type.as_str() {
            mil_ops::SIGMOID => Some(Self::Sigmoid),
            mil_ops::GELU => Some(Self::Gelu),
            mil_ops::ELU => Some(Self::Elu {
                alpha: immediate_float(operation.inputs.get("alpha")?)?,
            }),
            mil_ops::SOFTPLUS => Some(Self::Softplus),
            _ => None,
        }
    }
}

fn replace_functions(block: &mut Block, inputs: &[String]) -> bool {
    if !block.operations.iter().any(|o| Function::of(o).is_some()) {
        return false;
    }
    let mut names: HashSet<String> = block
        .operations
        .iter()
        .flat_map(|operation| operation.outputs.iter().map(|output| output.name.clone()))
        .chain(inputs.iter().cloned())
        .collect();
    let mut operations = Vec::with_capacity(2 * block.operations.len());
    for mut operation in std::mem::take(&mut block.operations) {
        let Some(function) = Function::of(&operation) else {
            operations.push(operation);
            continue;
        };
        let x = operation.inputs.remove("x").expect("the function's input");
        let mut replacement = Replacement {
            output: operation.outputs.remove(0),
            operations: &mut operations,
            names: &mut names,
        };
        let (last, x, y) = match function {
            Function::Sigmoid => replacement.sigmoid(x),
            Function::Gelu => replacement.gelu(x),
            Function::Elu { alpha } => replacement.elu(x, alpha),
            Function::Softplus => replacement.softplus(x),
        };
        let output = replacement.output;
        operations.push(mil_operation(last, x, Some(y), output));
    }
    block.operations = operations;
    true
}

/// The operations that replace one function. Each method returns the last of them, which produces
/// the function's output. Errors are in float16 steps (ULP), the largest for any float16 input on
/// the Neural Engine of an M4 Max (macOS 27.3.1).
struct Replacement<'a> {
    output: NamedValueType,
    operations: &'a mut Vec<MilOperation>,
    names: &'a mut HashSet<String>,
}

type Last = (&'static str, Argument, Argument);

impl Replacement<'_> {
    /// `exp(min(x, 0)) / (1 + exp(-|x|))`, within 9 ULP. `1 / (1 + exp(-x))` would be 0 below
    /// -11.09, where `exp(-x)` overflows.
    fn sigmoid(&mut self, x: Argument) -> Last {
        let negative = self.binary(mil_ops::MINIMUM, x.clone(), scalar(0.0));
        let numerator = self.unary(mil_ops::EXP, negative);
        let decay = self.exp_of_negative_magnitude(x);
        let divisor = self.binary(mil_ops::ADD, decay, scalar(1.0));
        (mil_ops::DIV, numerator, divisor)
    }

    /// `relu(x) - t exp(-t^2 / 2) / P(t)` with `t = min(|x|, 6)`, within 9 ULP.
    ///
    /// `gelu(x)` is `relu(x) - t Q(t)` for the upper tail `Q` of the normal distribution, and the
    /// cubic `P` fits `exp(-t^2 / 2) / Q(t)` to 0.3% up to 5.6. Beyond, the term is below the
    /// smallest float16, and the bound on `t` keeps its square from overflowing.
    fn gelu(&mut self, x: Argument) -> Last {
        const P: [f32; 4] = [1.994294, 1.6589, 0.185539, -0.015283];
        let magnitude = self.unary(mil_ops::ABS, x.clone());
        let t = self.binary(mil_ops::MINIMUM, magnitude, scalar(6.0));
        let fit = self.polynomial(&t, &P);
        let square = self.binary(mil_ops::MUL, t.clone(), t.clone());
        let exponent = self.binary(mil_ops::MUL, square, scalar(-0.5));
        let density = self.unary(mil_ops::EXP, exponent);
        let product = self.binary(mil_ops::MUL, t, density);
        let tail = self.binary(mil_ops::DIV, product, fit);
        let positive = self.unary(mil_ops::RELU, x);
        (mil_ops::SUB, positive, tail)
    }

    /// `relu(x) + alpha tanh(m / 2) (exp(m) + 1)` with `m = min(x, 0)`, within 12 ULP. The product
    /// is `exp(m) - 1` without the cancellation near 0.
    fn elu(&mut self, x: Argument, alpha: f32) -> Last {
        let negative = self.binary(mil_ops::MINIMUM, x.clone(), scalar(0.0));
        let exp = self.unary(mil_ops::EXP, negative.clone());
        let sum = self.binary(mil_ops::ADD, exp, scalar(1.0));
        let half = self.binary(mil_ops::MUL, negative, scalar(0.5));
        let tanh = self.unary(mil_ops::TANH, half);
        let mut product = self.binary(mil_ops::MUL, tanh, sum);
        if alpha != 1.0 {
            product = self.binary(mil_ops::MUL, product, scalar(alpha));
        }
        let positive = self.unary(mil_ops::RELU, x);
        (mil_ops::ADD, positive, product)
    }

    /// `relu(x) + log(1 + e)` with `e = exp(-|x|)`, within 10 ULP. The logarithm is
    /// `2 artanh(s)` with `s = e / (2 + e)`, at most 1/3, by three terms of its series.
    fn softplus(&mut self, x: Argument) -> Last {
        let decay = self.exp_of_negative_magnitude(x.clone());
        let divisor = self.binary(mil_ops::ADD, decay.clone(), scalar(2.0));
        let s = self.binary(mil_ops::DIV, decay, divisor);
        let square = self.binary(mil_ops::MUL, s.clone(), s.clone());
        let series = self.polynomial(&square, &[2.0, 2.0 / 3.0, 2.0 / 5.0]);
        let logarithm = self.binary(mil_ops::MUL, series, s);
        let positive = self.unary(mil_ops::RELU, x);
        (mil_ops::ADD, positive, logarithm)
    }

    fn exp_of_negative_magnitude(&mut self, x: Argument) -> Argument {
        let magnitude = self.unary(mil_ops::ABS, x);
        let negative = self.binary(mil_ops::MUL, magnitude, scalar(-1.0));
        self.unary(mil_ops::EXP, negative)
    }

    /// The polynomial in `t` with `coefficients` from the constant term up, by Horner's rule.
    fn polynomial(&mut self, t: &Argument, coefficients: &[f32]) -> Argument {
        let [lower @ .., highest] = coefficients else {
            unreachable!("a polynomial has coefficients");
        };
        let mut lower = lower.iter().rev();
        let next = lower.next().expect("a polynomial has a linear term");
        let product = self.binary(mil_ops::MUL, t.clone(), scalar(*highest));
        let mut value = self.binary(mil_ops::ADD, product, scalar(*next));
        for &coefficient in lower {
            let product = self.binary(mil_ops::MUL, value, t.clone());
            value = self.binary(mil_ops::ADD, product, scalar(coefficient));
        }
        value
    }

    fn unary(&mut self, mil_op: &str, x: Argument) -> Argument {
        self.emit(mil_op, x, None)
    }

    fn binary(&mut self, mil_op: &str, x: Argument, y: Argument) -> Argument {
        self.emit(mil_op, x, Some(y))
    }

    fn emit(&mut self, mil_op: &str, x: Argument, y: Option<Argument>) -> Argument {
        let mut name = format!("{}_{mil_op}", self.output.name);
        while !self.names.insert(name.clone()) {
            name.push('_');
        }
        let value = NamedValueType {
            name: name.clone(),
            r#type: self.output.r#type.clone(),
        };
        self.operations.push(mil_operation(mil_op, x, y, value));
        CoremlMlProgramConverter::create_name_argument(name)
    }
}

fn scalar(value: f32) -> Argument {
    CoremlMlProgramConverter::create_immediate_float16(value)
}

fn mil_operation(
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

/// The value of a float32 scalar that is written into the operation.
fn immediate_float(argument: &Argument) -> Option<f32> {
    let Some(Binding::Value(constant)) = &argument.arguments.first()?.binding else {
        return None;
    };
    let Some(value::Value::ImmediateValue(immediate)) = &constant.value else {
        return None;
    };
    let Some(value::immediate_value::Value::Tensor(tensor)) = &immediate.value else {
        return None;
    };
    match &tensor.value {
        Some(tensor_value::Value::Floats(floats)) => floats.values.first().copied(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::converters::GraphConverter;
    use crate::graph::{DataType, Dimension, GraphInfo, Operand, OperandDescriptor, OperandKind};
    use crate::mlcontextoptions::CoremlFloat16Precision;
    use crate::operator_options::MLEluOptions;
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

    /// Every function that is replaced, one after the other. Two values already have names the
    /// rewrite would choose.
    fn activations(data_type: DataType) -> GraphInfo {
        let value = |name, kind| operand(name, kind, data_type, &[2, 3]);
        let elu = MLEluOptions {
            alpha: 2.5,
            ..Default::default()
        };
        GraphInfo {
            operands: vec![
                value("s_minimum", OperandKind::Input),
                value("s_exp", OperandKind::Intermediate),
                value("s", OperandKind::Intermediate),
                value("g", OperandKind::Intermediate),
                value("e", OperandKind::Intermediate),
                value("y", OperandKind::Output),
            ],
            input_operands: vec![0],
            output_operands: vec![5],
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
                Operation::Gelu {
                    input: 2,
                    options: None,
                    outputs: vec![3],
                },
                Operation::Elu {
                    input: 3,
                    options: Some(elu),
                    outputs: vec![4],
                },
                Operation::Softplus {
                    input: 4,
                    options: None,
                    outputs: vec![5],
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
    fn every_float16_function_is_replaced() {
        const FUNCTIONS: [&str; 4] = ["sigmoid", "gelu", "elu", "softplus"];
        for (graph, functions, exponentials) in [
            (activations(DataType::Float16), [1, 1, 1, 1], 5),
            (gru_cell(DataType::Float16), [2, 0, 0, 0], 4),
        ] {
            let program = convert(&graph);
            let plain = operations(&program);
            assert_eq!(FUNCTIONS.map(|f| count(&plain, f)), functions);
            let program = CoremlMlProgramConverter::rewrite_for_neural_engine(&program).unwrap();
            let rewritten = operations(&program);
            assert_eq!(FUNCTIONS.map(|f| count(&rewritten, f)), [0; 4]);
            assert_eq!(count(&rewritten, "exp"), exponentials);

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
    fn programs_without_a_float16_function_are_left_alone() {
        let rewrite = CoremlMlProgramConverter::rewrite_for_neural_engine;
        assert_eq!(rewrite(&convert(&activations(DataType::Float32))), None);
        // The exact lowering evaluates them in float32, which the Neural Engine does not run.
        let graph = activations(DataType::Float16);
        let exact = CoremlMlProgramConverter
            .convert_with_float16_precision(&graph, CoremlFloat16Precision::Exact)
            .unwrap();
        assert_eq!(rewrite(&exact.data), None);
        let rewritten = rewrite(&convert(&graph)).unwrap();
        assert_eq!(rewrite(&rewritten), None);
    }
}
