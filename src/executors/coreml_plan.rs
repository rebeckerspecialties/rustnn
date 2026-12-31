//! Where Core ML intends to run each operation of a loaded model (`MLComputePlan`).

use super::*;

/// Planned placement of one ML Program operation.
///
/// This is Core ML's plan for the compute units the model was loaded with, not a measurement of
/// a prediction. `preferred` is `None` for an operation the plan has no device for, such as a
/// constant.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct CoremlPlacement {
    /// Enclosing function and blocks, for example `main` or `main/while_loop:last/1`, where the
    /// last number is the block of the loop: 0 the condition, 1 the body.
    pub block: String,
    /// MIL operation type.
    pub operator: String,
    /// Name of the first output.
    pub output: String,
    /// `cpu`, `gpu` or `ane`.
    pub preferred: Option<&'static str>,
    /// Devices that can run the operation.
    pub supported: Vec<&'static str>,
    /// Core ML's estimate of the share of the model's cost, where it gives one.
    pub cost: Option<f64>,
}

fn failed(reason: impl std::fmt::Display) -> GraphError {
    GraphError::CoremlRuntimeFailed {
        reason: format!("MLComputePlan: {reason}"),
    }
}

unsafe fn elements(array: *mut AnyObject) -> Vec<*mut AnyObject> {
    if array.is_null() {
        return Vec::new();
    }
    let count: usize = unsafe { msg_send![array, count] };
    (0..count)
        .map(|index| unsafe { msg_send![array, objectAtIndex: index] })
        .collect()
}

unsafe fn device_name(device: *mut AnyObject) -> Option<&'static str> {
    if device.is_null() {
        return None;
    }
    let classes = [
        (c"MLCPUComputeDevice", "cpu"),
        (c"MLGPUComputeDevice", "gpu"),
        (c"MLNeuralEngineComputeDevice", "ane"),
    ];
    classes.into_iter().find_map(|(class, name)| {
        let class = AnyClass::get(class)?;
        let same: Bool = unsafe { msg_send![device, isKindOfClass: class] };
        same.as_bool().then_some(name)
    })
}

unsafe fn walk(
    plan: *mut AnyObject,
    block: *mut AnyObject,
    path: &str,
    found: &mut Vec<CoremlPlacement>,
) {
    unsafe {
        for operation in elements(msg_send![block, operations]) {
            let operator: *mut AnyObject = msg_send![operation, operatorName];
            let operator = nsstring_to_string(operator);
            let output = match elements(msg_send![operation, outputs]).first() {
                Some(&output) => {
                    let name: *mut AnyObject = msg_send![output, name];
                    nsstring_to_string(name)
                }
                None => String::new(),
            };
            let usage: *mut AnyObject =
                msg_send![plan, computeDeviceUsageForMLProgramOperation: operation];
            let (mut preferred, mut supported) = (None, Vec::new());
            if !usage.is_null() {
                preferred = device_name(msg_send![usage, preferredComputeDevice]);
                supported = elements(msg_send![usage, supportedComputeDevices])
                    .into_iter()
                    .filter_map(|device| device_name(device))
                    .collect();
            }
            let cost: *mut AnyObject =
                msg_send![plan, estimatedCostOfMLProgramOperation: operation];
            let cost = (!cost.is_null()).then(|| -> f64 { msg_send![cost, weight] });
            let name = operator
                .rsplit_once('.')
                .map_or(operator.as_str(), |(_, name)| name)
                .to_string();
            for (index, nested) in elements(msg_send![operation, blocks])
                .into_iter()
                .enumerate()
            {
                walk(
                    plan,
                    nested,
                    &format!("{path}/{name}:{output}/{index}"),
                    found,
                );
            }
            found.push(CoremlPlacement {
                block: path.to_string(),
                operator: name,
                output,
                preferred,
                supported,
                cost,
            });
        }
    }
}

unsafe fn walk_structure(
    plan: *mut AnyObject,
    structure: *mut AnyObject,
    prefix: &str,
    found: &mut Vec<CoremlPlacement>,
) {
    unsafe {
        let program: *mut AnyObject = msg_send![structure, program];
        if !program.is_null() {
            let functions: *mut AnyObject = msg_send![program, functions];
            for name in elements(msg_send![functions, allKeys]) {
                let function: *mut AnyObject = msg_send![functions, objectForKey: name];
                let path = format!("{prefix}{}", nsstring_to_string(name));
                walk(plan, msg_send![function, block], &path, found);
            }
        }
        let pipeline: *mut AnyObject = msg_send![structure, pipeline];
        if !pipeline.is_null() {
            let models = elements(msg_send![pipeline, subModels]);
            for (index, model) in models.into_iter().enumerate() {
                walk_structure(plan, model, &format!("{prefix}{index}/"), found);
            }
        }
    }
}

impl CompiledCoremlModel {
    /// Plans the loaded asset or `.mlmodelc` for the compute units of the successful load.
    /// Core ML prepares the model again for this, so do not call it inside a measurement.
    pub(crate) fn compute_plan(&self) -> Result<Vec<CoremlPlacement>, GraphError> {
        let Some(class) = AnyClass::get(c"MLComputePlan") else {
            return Err(failed("needs iOS 17.4, macOS 14.4 or newer"));
        };
        let units: isize = match self.compute_unit {
            "CPU_AND_NE" => 3,
            "CPU_AND_GPU" => 1,
            _ => 0,
        };
        autoreleasepool(|_| unsafe {
            let config: *mut AnyObject = msg_send![class!(MLModelConfiguration), new];
            let _config = ReleaseOnDrop(config);
            let () = msg_send![config, setComputeUnits: units];
            let (sender, receiver) = mpsc::sync_channel(1);
            let completion = RcBlock::new(move |plan: *mut AnyObject, error: *mut AnyObject| {
                let result = if plan.is_null() {
                    Err(ns_error_to_string(error, "no plan"))
                } else {
                    let _: *mut AnyObject = msg_send![plan, retain];
                    Ok(plan as usize)
                };
                let _ = sender.send(result);
            });
            match &self.backing {
                CoremlModelBacking::InMemory { asset, .. } => {
                    let (): () = msg_send![class,
                        loadModelAsset: *asset,
                        configuration: config,
                        completionHandler: &*completion];
                }
                CoremlModelBacking::OnDisk { compiled_dir, .. } => {
                    let path = nsstring_from_str(&compiled_dir.to_string_lossy())?;
                    let url: *mut AnyObject = msg_send![class!(NSURL), fileURLWithPath: path];
                    let (): () = msg_send![class,
                        loadContentsOfURL: url,
                        configuration: config,
                        completionHandler: &*completion];
                }
                CoremlModelBacking::Persistent => {
                    return Err(failed("not available for a bundle of the cache"));
                }
            }
            let plan = receiver
                .recv()
                .map_err(|_| failed("the callback was dropped"))?
                .map_err(failed)? as *mut AnyObject;
            let _plan = ReleaseOnDrop(plan);
            let mut found = Vec::new();
            walk_structure(plan, msg_send![plan, modelStructure], "", &mut found);
            Ok(found)
        })
    }
}
