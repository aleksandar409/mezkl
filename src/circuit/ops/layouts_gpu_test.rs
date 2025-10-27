#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::ops::layouts::pairwise;
    use crate::circuit::ops::base::BaseOp;
    use crate::circuit::BaseConfig;
    use crate::circuit::region::{RegionCtx, RegionSettings};
    use crate::tensor::ValTensor;
    use halo2curves::bn256::Fr as Fp;
    use halo2_proofs::circuit::Value;

    #[test]
    fn test_pairwise_gpu_integration() {
        // Create a large tensor to trigger GPU acceleration
        let size = 2000; // Larger than 1000 threshold
        let a_values: Vec<Fp> = (0..size).map(|i| Fp::from(i as u64)).collect();
        let b_values: Vec<Fp> = (0..size).map(|i| Fp::from((i + 1) as u64)).collect();
        
        let a = ValTensor::from(a_values.iter().map(|&x| ValType::Value(Value::known(x))).collect::<Vec<_>>());
        let b = ValTensor::from(b_values.iter().map(|&x| ValType::Value(Value::known(x))).collect::<Vec<_>>());
        
        let config = BaseConfig::dummy(12, 2);
        let mut region = RegionCtx::new_dummy(0, 2, RegionSettings::all_true(65536, 4));
        
        // Test addition
        let result = pairwise(&config, &mut region, &[a.clone(), b.clone()], BaseOp::Add).unwrap();
        
        // Verify result
        let expected_values: Vec<Fp> = (0..size).map(|i| Fp::from((2 * i + 1) as u64)).collect();
        let result_values: Vec<Fp> = result.get_felt_evals().unwrap().iter().map(|&x| x).collect();
        
        assert_eq!(result_values, expected_values);
    }

    #[test]
    fn test_pairwise_cpu_fallback() {
        // Create a small tensor to use CPU fallback
        let size = 100; // Smaller than 1000 threshold
        let a_values: Vec<Fp> = (0..size).map(|i| Fp::from(i as u64)).collect();
        let b_values: Vec<Fp> = (0..size).map(|i| Fp::from((i + 1) as u64)).collect();
        
        let a = ValTensor::from(a_values.iter().map(|&x| ValType::Value(Value::known(x))).collect::<Vec<_>>());
        let b = ValTensor::from(b_values.iter().map(|&x| ValType::Value(Value::known(x))).collect::<Vec<_>>());
        
        let config = BaseConfig::dummy(12, 2);
        let mut region = RegionCtx::new_dummy(0, 2, RegionSettings::all_true(65536, 4));
        
        // Test multiplication
        let result = pairwise(&config, &mut region, &[a.clone(), b.clone()], BaseOp::Mult).unwrap();
        
        // Verify result
        let expected_values: Vec<Fp> = (0..size).map(|i| Fp::from((i * (i + 1)) as u64)).collect();
        let result_values: Vec<Fp> = result.get_felt_evals().unwrap().iter().map(|&x| x).collect();
        
        assert_eq!(result_values, expected_values);
    }
}
