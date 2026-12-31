//! `MLGraph::rustnn_coreml_compute_plan` reports where the operations of a loaded model run.
#![cfg(all(target_vendor = "apple", feature = "coreml-runtime"))]

use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLOperandDescriptor,
    MLPowerPreference,
};
use rustnn::operator_enums::MLOperandDataType;

/// `topk` must stay on the CPU: the Neural Engine selects along the mirrored axis.
#[test]
fn top_k_is_planned_for_the_cpu_under_every_request() {
    for (accelerated, power) in [
        (false, MLPowerPreference::Default),
        (true, MLPowerPreference::HighPerformance),
        (true, MLPowerPreference::LowPower),
    ] {
        let options =
            MLContextOptions::new(power, accelerated).with_rustnn_backend_hint(Backend::Coreml);
        let mut context = MLContext::create(&options).unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let descriptor = MLOperandDescriptor::new(MLOperandDataType::Float16, vec![64, 32]);
        let x = builder.input("x", &descriptor).unwrap();
        let selected = builder.top_k(x, 8).unwrap();
        let outputs = MLNamedOperands::from([("values", selected[0]), ("ids", selected[1])]);
        let graph = builder.build(&outputs).unwrap();
        let plan = graph.rustnn_coreml_compute_plan().unwrap().unwrap();
        let top_k = plan.iter().find(|p| p.operator == "topk").unwrap();
        assert_eq!(top_k.preferred, Some("cpu"), "{plan:?}");
        assert_eq!(top_k.block, "main");
    }
}
