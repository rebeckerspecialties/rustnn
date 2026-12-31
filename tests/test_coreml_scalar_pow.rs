//! Constant scalar powers retain the boundary rank expected by CoreML.
#![cfg(feature = "coreml-runtime")]
use rustnn::converters::{CoremlMlProgramConverter, GraphConverter};
use rustnn::executors::coreml::{CoremlInput, run_coreml_with_inputs_with_weights};
use rustnn::mlcontext::{MLNamedOperands, MLOperandDescriptor};
use rustnn::mlgraphbuilder::MLGraphBuilder;
use rustnn::operator_enums::MLOperandDataType;
#[test]
fn scalar_constant_power_as_output_and_intermediate() {
    for intermediate in [false, true] {
        let mut b = MLGraphBuilder::new_uncompiled();
        let d = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![]);
        let base = b
            .constant_from_bytes(&d, 64f32.to_le_bytes().to_vec())
            .unwrap();
        let exponent = b
            .constant_from_bytes(&d, (-0.5f32).to_le_bytes().to_vec())
            .unwrap();
        let power = b.pow(base, exponent).unwrap();
        let (output, inputs, expected) = if intermediate {
            let x = b
                .input(
                    "x",
                    &MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2]),
                )
                .unwrap();
            (
                b.mul(x, power).unwrap(),
                vec![CoremlInput {
                    name: "x".into(),
                    shape: vec![2],
                    data: vec![2., -4.],
                }],
                vec![0.25, -0.5],
            )
        } else {
            (power, vec![], vec![0.125])
        };
        let mut outputs = MLNamedOperands::new();
        outputs.insert("result", output);
        let graph = b.finish_graph_info(&outputs).unwrap();
        let converted = CoremlMlProgramConverter.convert(&graph).unwrap();
        for attempt in run_coreml_with_inputs_with_weights(
            &converted.data,
            converted.weights_data.as_deref(),
            inputs,
        )
        .unwrap()
        {
            let actual = attempt.result.unwrap();
            assert_eq!(actual[0].data, expected, "{}", attempt.compute_unit);
        }
    }
}

/// Two rank-zero constants give a rank-zero result in MIL, while the converter declares `[1]`.
/// Constant folding hides that for float32, so float16 is the case that reaches the compiler.
#[test]
fn arithmetic_on_two_scalar_constants_keeps_the_declared_rank() {
    use half::f16;
    type Binary = fn(
        &mut MLGraphBuilder<'static, 'static>,
        rustnn::mlcontext::MLOperand,
        rustnn::mlcontext::MLOperand,
    ) -> Result<rustnn::mlcontext::MLOperand, rustnn::error::GraphBuilderError>;
    let operations: [(&str, Binary, f32); 7] = [
        ("add", |b, x, y| b.add(x, y), 10.),
        ("sub", |b, x, y| b.sub(x, y), 6.),
        ("mul", |b, x, y| b.mul(x, y), 16.),
        ("div", |b, x, y| b.div(x, y), 4.),
        ("max", |b, x, y| b.max(x, y), 8.),
        ("min", |b, x, y| b.min(x, y), 2.),
        ("pow", |b, x, y| b.pow(x, y), 64.),
    ];
    for (name, operation, expected) in operations {
        let mut b = MLGraphBuilder::new_uncompiled();
        let d = MLOperandDescriptor::new(MLOperandDataType::Float16, vec![]);
        let mut constant = |value: f32| b.constant_from_vec(&d, vec![f16::from_f32(value)]);
        let (x, y) = (constant(8.).unwrap(), constant(2.).unwrap());
        let half = operation(&mut b, x, y).unwrap();
        let result = b.cast(half, MLOperandDataType::Float32).unwrap();
        let outputs = MLNamedOperands::from([("result", result)]);
        let graph = b.finish_graph_info(&outputs).unwrap();
        let converted = CoremlMlProgramConverter.convert(&graph).unwrap();
        let attempts = run_coreml_with_inputs_with_weights(
            &converted.data,
            converted.weights_data.as_deref(),
            vec![],
        );
        for attempt in attempts.unwrap() {
            let actual = attempt.result.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                actual[0].data,
                [expected],
                "{name} {}",
                attempt.compute_unit
            );
        }
    }
}
