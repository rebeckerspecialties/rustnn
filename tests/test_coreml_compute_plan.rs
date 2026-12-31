//! `MLGraph::rustnn_coreml_compute_plan` reports the operations of a loaded model, those inside a
//! loop included.
#![cfg(all(target_vendor = "apple", feature = "coreml-runtime"))]

use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLOperandDescriptor,
    MLPowerPreference,
};
use rustnn::mlcontextoptions::{RustNNOptions, ScanForm};
use rustnn::mlgraphbuilder::MLScanOutputs;
use rustnn::operator_enums::MLOperandDataType;

#[test]
fn the_plan_reaches_into_a_loop() {
    let mut tuning = RustNNOptions::default();
    tuning.scan_form = ScanForm::Loop;
    let options = MLContextOptions::new(MLPowerPreference::Default, false)
        .with_rustnn_backend_hint(Backend::Coreml)
        .with_rustnn_options(tuning);
    let mut context = MLContext::create(&options).unwrap();
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let mut input = |name: &str, shape: &[u64]| {
        let descriptor = MLOperandDescriptor::new(MLOperandDataType::Float32, shape.to_vec());
        builder.input(name, &descriptor).unwrap()
    };
    let (state, x) = (input("state", &[4]), input("x", &[3, 4]));
    let scanned = builder
        .scan(&[state], &[x], &[], |body, at| {
            let next = body.tanh(at.states[0])?;
            let next = body.add(next, at.slices[0])?;
            Ok(MLScanOutputs {
                states: vec![next],
                outputs: vec![],
            })
        })
        .unwrap();
    let graph = builder
        .build(&MLNamedOperands::from([("y", scanned.states[0])]))
        .unwrap();
    let plan = graph.rustnn_coreml_compute_plan().unwrap().unwrap();
    let outer: Vec<_> = plan.iter().filter(|p| p.block == "main").collect();
    assert!(outer.iter().any(|p| p.operator == "while_loop"), "{plan:?}");
    let body = |operator: &str| {
        plan.iter()
            .find(|p| p.operator == operator)
            .unwrap_or_else(|| panic!("no {operator} in {plan:?}"))
    };
    assert!(body("tanh").block.starts_with("main/while_loop:"));
    // The context asked for the CPU, so nothing else can be planned.
    for placement in &plan {
        assert!(matches!(placement.preferred, None | Some("cpu")));
    }
}
