//! Opt-in source compiler for native application qualification.
use super::{CoremlComputeUnits, CoremlNativeSession};
use crate::{converters, error::GraphError, protos::coreml::specification::Model};
use prost::Message;
use std::path::Path;

impl CoremlNativeSession {
    /// Parse a local WebNN JSON/text bundle, lower its static graph to native
    /// MIL, emit a compiled bundle locally, and load native pipeline children.
    ///
    /// This explicitly selects the experimental block-local numerical profile;
    /// it does not change the portable WebNN backend's default lowering. Models
    /// and policies must be qualified against their original accuracy gates.
    /// Compressed affine leaves and bounded expansion are enabled only on watchOS.
    /// No network access, helper process, or host inference stage is used.
    pub fn compile_webnn_source(
        path: impl AsRef<Path>,
        policy: CoremlComputeUnits,
    ) -> Result<Self, GraphError> {
        Self::compile_webnn_source_with_progress(path, policy, |_| {})
    }
    /// The same local compiler with coarse setup-only progress notifications.
    /// Notifications never expose tensor values and are not used by prediction.
    pub fn compile_webnn_source_with_progress(
        path: impl AsRef<Path>,
        policy: CoremlComputeUnits,
        mut progress: impl FnMut(&str),
    ) -> Result<Self, GraphError> {
        let lowering_error = |reason: String| GraphError::ConversionFailed {
            format: "coreml".into(),
            reason,
        };
        progress("parse/start");
        let (data, mut weights) =
            converters::CoremlMlProgramConverter.convert_source_file_backed(path)?;
        progress("convert/done");
        let mut model =
            Model::decode(data.as_slice()).map_err(|e| lowering_error(e.to_string()))?;
        drop(data);
        converters::coreml_projection::apply_file_backed(
            &mut model,
            &mut weights,
            cfg!(target_os = "watchos"),
        )
        .map_err(lowering_error)?;
        #[cfg(not(target_os = "watchos"))]
        if policy == CoremlComputeUnits::CpuOnly {
            converters::coreml_projection::compress_cpu_constants(&mut model);
        }
        progress("projection/done");
        converters::coreml_numerics::apply(&mut model);
        progress("numerics/done");
        converters::coreml_assets::compact_file_backed(&mut model, &mut weights)
            .map_err(lowering_error)?;
        progress("compact/done");
        converters::coreml_partition::split(&mut model, 1024)?;
        progress("partition/done");
        #[cfg(target_os = "watchos")]
        {
            let expansions =
                converters::coreml_packed::bound_packed_matmuls(&mut model, 2 * 1024 * 1024);
            converters::coreml_local_producers::clone_for_packed_children(&mut model, &expansions);
        }
        let data = model.encode_to_vec();
        drop(model);
        progress("bundle/start");
        let result = Self::compile_file_backed_with_progress(data, weights, policy, &mut progress)?;
        progress("bundle/done");
        Ok(result)
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::*;
    use crate::executors::coreml::{
        ReleaseOnDrop, collect_outputs, create_multi_array, fill_multiarray_from_bytes, map_dtype,
        ns_error_to_string, nsarray_to_i64_vec, nsarray_to_strings, nsstring_from_str,
    };
    use crate::graph::DataType;
    use crate::mlcontext::{MLGraphBuilder, MLNamedOperands, MLOperandDescriptor};
    use crate::operator_enums::MLOperandDataType;
    use objc::rc::autoreleasepool;
    use objc::runtime::Object;
    use objc::{class, msg_send, sel, sel_impl};

    #[test]
    fn source_session_predicts_across_projection_numerics_and_partitioning() {
        const WIDTH: usize = 32;
        // Together the two rewrites take this graph past the source compiler's
        // partition target. Removing either pass leaves a single program.
        const LAYERS: usize = 12;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("rotation.webnn");
        let mut builder = MLGraphBuilder::new_uncompiled();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, WIDTH as u64]);
        let mut state = builder.input("carry", &desc).unwrap();
        // Each row moves its input one column to the right. A full K=32
        // block admits the projection rewrite. Squaring and taking a root
        // activates the numerical rewrite without losing the input pattern.
        let matrix: Vec<f32> = (0..WIDTH * WIDTH)
            .map(|i| f32::from((i / WIDTH + 1) % WIDTH == i % WIDTH))
            .collect();
        let matrix = builder
            .constant_from_slice(
                &MLOperandDescriptor::new(MLOperandDataType::Float32, vec![WIDTH as u64; 2]),
                &matrix,
            )
            .unwrap();
        for _ in 0..LAYERS {
            let projected = builder.matmul(state, matrix).unwrap();
            let squared = builder.mul(projected, projected).unwrap();
            state = builder.sqrt(squared).unwrap();
        }
        builder
            .rustnn_save_webnn(&MLNamedOperands::from([("rotated", state)]), &path)
            .unwrap();
        assert!(path.with_extension("safetensors").is_file());

        let mut children = 0;
        let mut session = CoremlNativeSession::compile_webnn_source_with_progress(
            &path,
            CoremlComputeUnits::CpuOnly,
            |phase| {
                if phase.starts_with("child/") && phase.ends_with("/done") {
                    children += 1;
                }
            },
        )
        .unwrap();
        assert!(
            children >= 2,
            "expected multiple native children, loaded {children}"
        );

        // The session owns the loaded model. The pool holds the borrowed
        // features, and the guards own the two retained feature providers.
        autoreleasepool(|| unsafe {
            let dtype = map_dtype(DataType::Float32);
            let key = nsstring_from_str("carry").unwrap();
            let description: *mut Object = msg_send![session.model.model, modelDescription];
            let inputs: *mut Object = msg_send![description, inputDescriptionsByName];
            let keys: *mut Object = msg_send![inputs, allKeys];
            assert_eq!(nsarray_to_strings(keys), ["carry"]);
            let input: *mut Object = msg_send![inputs, objectForKey: key];
            let constraint: *mut Object = msg_send![input, multiArrayConstraint];
            let shape: *mut Object = msg_send![constraint, shape];
            let code: i64 = msg_send![constraint, dataType];
            assert_eq!(nsarray_to_i64_vec(shape).unwrap(), [1, WIDTH as i64]);
            assert_eq!(code, i64::from(dtype));

            for offset in [-11., 7.] {
                let values: Vec<f32> = (0..WIDTH).map(|i| (i as f32 + offset) * 0.25).collect();
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let array = create_multi_array(&[1, WIDTH as i64], dtype).unwrap();
                fill_multiarray_from_bytes(array, &bytes, DataType::Float32, dtype).unwrap();
                let feature: *mut Object =
                    msg_send![class!(MLFeatureValue), featureValueWithMultiArray: array];
                let dict: *mut Object =
                    msg_send![class!(NSDictionary), dictionaryWithObject: feature forKey: key];
                let alloc: *mut Object = msg_send![class!(MLDictionaryFeatureProvider), alloc];
                let mut error: *mut Object = std::ptr::null_mut();
                let provider: *mut Object =
                    msg_send![alloc, initWithDictionary: dict error: &mut error];
                assert!(
                    !provider.is_null(),
                    "{}",
                    ns_error_to_string(error, "input provider failed")
                );
                let provider = ReleaseOnDrop(provider);
                let result = ReleaseOnDrop(
                    session
                        .predict_feature_provider(provider.0.cast())
                        .unwrap()
                        .cast(),
                );
                let outputs = collect_outputs(
                    result.0,
                    session.model.model,
                    &session.model.aliases,
                    None,
                    &std::collections::HashMap::new(),
                )
                .unwrap();
                let [out] = outputs.as_slice() else {
                    panic!("unexpected outputs: {outputs:?}")
                };
                assert_eq!(out.name, "rotated");
                assert_eq!(out.shape, [1, WIDTH as i64]);
                assert_eq!(out.data_type_code, i64::from(dtype));
                let mut expected: Vec<f32> = values.iter().map(|v| v.abs()).collect();
                expected.rotate_right(LAYERS % WIDTH);
                assert_eq!(out.data, expected);
            }
        });
    }
}
