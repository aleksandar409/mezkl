use crate::pfsys::{load_pk, TranscriptType, ProofType, StrategyType, create_proof_circuit, ProofSplitCommit};
use crate::pfsys::evm::aggregation_kzg::PoseidonTranscript;
use crate::graph::{GraphCircuit, GraphWitness};
use crate::circuit::CheckMode;
use crate::Commitments;
use crate::pfsys::Snark;
use halo2curves::bn256::{Bn256, Fr, G1Affine};
use halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme;
use halo2_proofs::poly::kzg::multiopen::{ProverSHPLONK, VerifierSHPLONK};
use halo2_proofs::poly::kzg::strategy::{SingleStrategy as KZGSingleStrategy, AccumulatorStrategy as KZGAccumulatorStrategy};
// use halo2_proofs::poly::commitment::Params;//0912
use snark_verifier::system::halo2::{compile, Config};
use snark_verifier::system::halo2::transcript::evm::EvmTranscript;
use snark_verifier::loader::native::NativeLoader;
use axum::{
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{post, get},
    Router,
    serve,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::Semaphore;
use tower_http::cors::CorsLayer;
use log::{info, error, warn};
use dirs;
use tokio::net::TcpListener;

/// Default path for the compiled circuit
pub const DEFAULT_COMPILED_CIRCUIT: &str = "compiled_circuit.json";
/// Default path for the proving key
pub const DEFAULT_PK: &str = "pk.key";

/// Global state for the service
static GLOBAL_STATE: OnceLock<Arc<Mutex<GlobalState>>> = OnceLock::new();

/// Model configuration structure
#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    /// Name of the model
    pub name: String,
    /// Path to the compiled circuit file
    pub circuit_path: String,
    /// Path to the proving key file
    pub pk_path: String,
    /// Path to the verification key file (optional, for witness generation)
    pub vk_path: Option<String>,
    /// Path to the SRS (Structured Reference String) file
    pub srs_path: String,
}

/// Service configuration structure
#[derive(Debug, Deserialize)]
pub struct ServiceConfig {
    /// List of model configurations
    pub models: Vec<ModelConfig>,
    /// Service settings configuration
    pub service: ServiceSettings,
}

/// Service settings structure
#[derive(Debug, Deserialize)]
pub struct ServiceSettings {
    /// Host address to bind the service to
    pub host: String,
    /// Port number to bind the service to
    pub port: u16,
    /// Maximum number of concurrent requests allowed
    pub max_concurrent: usize,
}

/// Model data containing loaded circuit, PK, VK, and params
#[derive(Debug, Clone)]
struct ModelData {
    pub circuit: Arc<GraphCircuit>,
    pub pk: Arc<halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>>,
    pub vk: Option<Arc<halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>>>,
    pub params: Arc<halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>>,
}

/// Global state containing the single model
#[derive(Debug)]
struct GlobalState {
    /// Single model data
    pub model: ModelData,
}

/// Global service state shared across all requests
#[derive(Clone, Debug)]
pub struct ServiceState {
    /// Semaphore for controlling concurrent requests
    pub semaphore: Arc<Semaphore>,
    /// Maximum number of concurrent requests allowed
    pub max_concurrent: usize,
}


/// Request structure for combined witness + proof generation
#[derive(Debug, Deserialize)]
pub struct GenWitnessAndProveRequest {
    /// Path to the input data file (JSON format)
    pub data_path: PathBuf,
    /// Path where the proof will be saved
    pub proof_path: PathBuf,
    /// Optional check mode for circuit validation
    pub check_mode: Option<String>,
    /// Optional proof type specification
    pub proof_type: Option<String>,
    /// Optional transcript type for the proof
    pub transcript_type: Option<String>,
}


/// Response structure for combined witness + proof generation requests
#[derive(Debug, Serialize)]
pub struct GenWitnessAndProveResponse {
    /// Whether the witness and proof generation was successful
    pub success: bool,
    /// Human-readable message about the result
    pub message: String,
    /// Path to the generated proof file (if successful)
    pub proof_path: Option<String>,
    /// Time taken for witness generation in milliseconds
    pub witness_elapsed_ms: u64,
    /// Time taken for proof generation in milliseconds
    pub proof_elapsed_ms: u64,
    /// Total time taken in milliseconds
    pub total_elapsed_ms: u64,
}

/// Response structure for health check requests
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    /// Current status of the service
    pub status: String,
}

/// Helper function to expand tilde in paths
fn expand_tilde(path: &str) -> PathBuf {
    if path.starts_with("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(&path[2..]);
        }
    }
    PathBuf::from(path)
}

/// Load configuration from file
fn load_config(config_path: &PathBuf) -> Result<ServiceConfig, Box<dyn std::error::Error>> {
    let config_content = std::fs::read_to_string(config_path)?;
    let config: ServiceConfig = serde_json::from_str(&config_content)?;
    Ok(config)
}



/// Combined witness generation and proof generation function (optimized - no witness file I/O)
async fn gen_witness_and_prove_with_preloaded_data(
    circuit: Arc<GraphCircuit>,
    pk: Arc<halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>>,
    vk: Option<Arc<halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>>>,
    srs: Arc<halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>>,
    data_path: PathBuf,
    proof_path: PathBuf,
    proof_type: ProofType,
    check_mode: CheckMode,
) -> Result<(GraphWitness, Snark<Fr, G1Affine>), Box<dyn std::error::Error>> {
    use crate::graph::input::GraphData;
    use crate::circuit::region::RegionSettings;
    use crate::Commitments;
    use halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme;
    use halo2curves::bn256::Bn256;
    use instant::Instant;
    
    let total_start_time = Instant::now();
    let witness_start_time = Instant::now();
    
    info!("Generating witness and proof with preloaded data from file: {:?}", data_path);
    
    // Load input data from file
    let graph_data = GraphData::from_path(data_path)?;
    
    // Get settings from pre-loaded circuit - no file I/O needed
    let settings = circuit.settings().clone();
    
    // Clone the circuit for processing
    let mut circuit_clone = (*circuit).clone();
    
    // Load input data - this is the main computation, but no file I/O for circuit/VK
    let mut input = circuit_clone.load_graph_input(&graph_data).await?;
    #[cfg(any(not(feature = "ezkl"), target_arch = "wasm32"))]
    let mut input = circuit_clone.load_graph_input(&graph_data)?;
    
    let commitment: Commitments = settings.run_args.commitment.into();
    let region_settings = RegionSettings::all_true(
        settings.run_args.decomp_base, 
        settings.run_args.decomp_legs
    );
    
    // Witness generation with preloaded data - no file I/O needed
    let witness = if settings.module_requires_polycommit() {
        match Commitments::from(settings.run_args.commitment) {
            Commitments::KZG => {
                circuit_clone.forward::<KZGCommitmentScheme<_>>(
                    &mut input,
                    vk.as_ref().map(|v| v.as_ref()),
                    Some(srs.as_ref()), // Use pre-loaded SRS
                    region_settings,
                )?
            }
            Commitments::IPA => {
                // For IPA, we would need IPA SRS parameters
                return Err("IPA commitment scheme not supported in preloaded witness mode".into());
            }
        }
    } else {
        circuit_clone.forward::<KZGCommitmentScheme<Bn256>>(
            &mut input,
            vk.as_ref().map(|v| v.as_ref()),
            None,
            region_settings,
        )?
    };
    
    let witness_elapsed = witness_start_time.elapsed();
    info!("Witness generation completed in {:?}", witness_elapsed);
    
    // Now use the witness for proof generation (in memory, no file I/O)
    let proof_start_time = Instant::now();
    
    // Load the witness into the circuit for proof generation
    circuit_clone.load_graph_witness(&witness)?;
    
    let pretty_public_inputs = circuit_clone.pretty_public_inputs(&witness)?;
    let public_inputs = circuit_clone.prepare_public_inputs(&witness)?;
    
    let strategy: StrategyType = proof_type.into();
    let transcript: TranscriptType = proof_type.into();
    let proof_split_commits: Option<ProofSplitCommit> = witness.clone().into();
    
    // Generate proof using pre-loaded PK and params
    let mut snark = match commitment {
        Commitments::KZG => {
            match strategy {
                StrategyType::Single => create_proof_circuit::<
                    KZGCommitmentScheme<Bn256>,
                    _,
                    ProverSHPLONK<_>,
                    VerifierSHPLONK<_>,
                    KZGSingleStrategy<_>,
                    _,
                    EvmTranscript<_, _, _, _>,
                    EvmTranscript<_, _, _, _>,
                >(
                    circuit_clone,
                    vec![public_inputs],
                    srs.as_ref(),
                    pk.as_ref(),
                    check_mode,
                    commitment,
                    transcript,
                    proof_split_commits,
                    None,
                ),
                StrategyType::Accum => {
                    let protocol = Some(compile(
                        srs.as_ref(),
                        pk.get_vk(),
                        Config::kzg().with_num_instance(vec![public_inputs.len()]),
                    ));

                    create_proof_circuit::<
                        KZGCommitmentScheme<Bn256>,
                        _,
                        ProverSHPLONK<_>,
                        VerifierSHPLONK<_>,
                        KZGAccumulatorStrategy<_>,
                        _,
                        PoseidonTranscript<NativeLoader, _>,
                        PoseidonTranscript<NativeLoader, _>,
                    >(
                        circuit_clone,
                        vec![public_inputs],
                        srs.as_ref(),
                        pk.as_ref(),
                        check_mode,
                        commitment,
                        transcript,
                        proof_split_commits,
                        protocol,
                    )
                }
            }
        }
        Commitments::IPA => {
            // For IPA, we would need to handle this case if needed
            return Err("IPA commitment scheme not supported in preloaded witness+prove mode".into());
        }
    }?;

    snark.pretty_public_inputs = pretty_public_inputs;

    // Save the proof
    snark.save(&proof_path)?;
    
    let proof_elapsed = proof_start_time.elapsed();
    let total_elapsed = total_start_time.elapsed();
    
    info!("Proof generation completed in {:?}", proof_elapsed);
    info!("Total witness + proof generation completed in {:?}", total_elapsed);
    
    Ok((witness, snark))
}

/// Starts the HTTP service for proof generation with multiple models
///
/// # Arguments
/// * `config_path` - Path to the configuration file
///
/// # Returns
/// Returns a Result indicating success or failure
pub async fn start_service(config_path: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    // Load configuration
    let config = load_config(&config_path)?;
    
    let host = config.service.host.clone();
    let port = config.service.port;
    let max_concurrent = config.service.max_concurrent;
    
    // Set GPU device FIRST to ensure proper context initialization
    #[cfg(feature = "gpu-accelerated")]
    {
        info!("Setting GPU device for service initialization...");
        crate::execute::set_device();
    }
    
    // Load the first (and only) model
    let model_config = config.models.first().ok_or("No model configuration found")?;
        
        // Expand tilde in paths
        let circuit_path = expand_tilde(&model_config.circuit_path);
        let pk_path = expand_tilde(&model_config.pk_path);
        let srs_path = expand_tilde(&model_config.srs_path);
    let vk_path = model_config.vk_path.as_ref().map(|p| expand_tilde(p));
        
        // Check if files exist
        if !circuit_path.exists() {
        return Err(format!("Circuit file not found: {:?}", circuit_path).into());
        }
        if !pk_path.exists() {
        return Err(format!("PK file not found: {:?}", pk_path).into());
        }
        if !srs_path.exists() {
        return Err(format!("SRS file not found: {:?}", srs_path).into());
    }
    if let Some(ref vk_path) = vk_path {
        if !vk_path.exists() {
            return Err(format!("VK file not found: {:?}", vk_path).into());
        }
        }
        
        // Load the circuit
    let circuit = GraphCircuit::load(circuit_path)?;
        
        // Load SRS parameters with proper logrows and commitment
        let logrows = circuit.settings().run_args.logrows;
        let commitment = circuit.settings().run_args.commitment.into();
        
    let params: halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256> = crate::execute::load_params_prover::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>>(
            Some(srs_path),
            logrows,
            commitment,
    )?;
        
        // Load proving key
    let pk = load_pk::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>, GraphCircuit>(
            pk_path,
        circuit.settings().clone(),
    )?;
    
    // Load verification key if provided
    let vk = if let Some(vk_path) = vk_path {
        crate::pfsys::load_vk::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>, GraphCircuit>(
            vk_path,
            circuit.settings().clone(),
        ).ok()
    } else {
        None
    };
    
    let model = ModelData {
        circuit: Arc::new(circuit),
        pk: Arc::new(pk),
        vk: vk.map(Arc::new),
        params: Arc::new(params),
    };
    
    // Initialize global state
    let global_state = Arc::new(Mutex::new(GlobalState { model }));
    GLOBAL_STATE.set(global_state).expect("Failed to set global state");
    
    // Create service state
    let state = ServiceState {
        semaphore: Arc::new(Semaphore::new(max_concurrent)),
        max_concurrent,
    };

    // Create router
    let app = Router::new()
        .route("/gen-witness-and-prove", post(gen_witness_and_prove_handler))
        .route("/health", get(health_handler))
        .layer(CorsLayer::permissive())
        .with_state(state);
    
    // Start server
    let addr: std::net::SocketAddr = format!("{}:{}", host, port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!("Server listening on {}", addr);
    
    serve(listener, app).await?;
    
    Ok(())
}



async fn health_handler(
    State(_state): State<ServiceState>,
) -> Result<Json<HealthResponse>, (StatusCode, String)> {
    Ok(Json(HealthResponse {
        status: "healthy".to_string(),
    }))
}


async fn gen_witness_and_prove_handler(
    State(state): State<ServiceState>,
    Json(request): Json<GenWitnessAndProveRequest>,
) -> Result<Json<GenWitnessAndProveResponse>, (StatusCode, String)> {
    let total_start_time = std::time::Instant::now();
    
    // Acquire semaphore permit for concurrency control
    let _permit = state.semaphore.acquire().await.map_err(|_| {
        error!("Failed to acquire semaphore permit");
        (StatusCode::SERVICE_UNAVAILABLE, "Service unavailable".to_string())
    })?;
    
    info!("current elapsed time ::: 1 : {:?}", total_start_time.elapsed());
    
    // Parse options
    let check_mode = match request.check_mode.as_deref() {
        Some("safe") => CheckMode::SAFE,
        Some("unsafe") => CheckMode::UNSAFE,
        _ => CheckMode::UNSAFE,
    };

    info!("current elapsed time ::: 2 : {:?}", total_start_time.elapsed());
    
    // Parse proof type
    let proof_type = match request.proof_type.as_deref() {
        Some("for-aggr") => ProofType::ForAggr,
        _ => ProofType::Single,
    };
    
    info!("current elapsed time ::: 3 : {:?}", total_start_time.elapsed());
    
    info!("current elapsed time ::: 4 : {:?}", total_start_time.elapsed());
    
    // Get model data
    let model_data = {
        info!("current elapsed time :::3-1 : {:?}", total_start_time.elapsed());
        let global_state = GLOBAL_STATE.get().expect("Global state not initialized");
        info!("current elapsed time :::3-2 : {:?}", total_start_time.elapsed());
        let global_guard = global_state.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock global state".to_string()))?;
        info!("current elapsed time :::3-3 : {:?}", total_start_time.elapsed());
        let model = global_guard.model.clone();
        info!("current elapsed time :::3-4 : {:?}", total_start_time.elapsed());
        model
    };
    
    info!("current elapsed time ::: 4 : {:?}", total_start_time.elapsed());
    // Use the optimized combined witness + proof generation with preloaded data
    let result = gen_witness_and_prove_with_preloaded_data(
        model_data.circuit,
        model_data.pk,
        model_data.vk,
        model_data.params,
        request.data_path.clone(),
        request.proof_path.clone(),
        proof_type,
        check_mode,
    ).await;
    
    match result {
        Ok((_witness, _snark)) => {
            let total_elapsed = total_start_time.elapsed().as_millis() as u64;
            info!("Witness and proof generated successfully in {}ms", total_elapsed);
            
            Ok(Json(GenWitnessAndProveResponse {
                success: true,
                message: "Witness and proof generated successfully".to_string(),
                proof_path: Some(request.proof_path.to_string_lossy().to_string()),
                witness_elapsed_ms: 0,
                proof_elapsed_ms: 0,
                total_elapsed_ms: total_elapsed,
            }))
        }
        Err(e) => {
            let total_elapsed = total_start_time.elapsed().as_millis() as u64;
            Ok(Json(GenWitnessAndProveResponse {
                success: false,
                message: format!("Witness and proof generation failed: {}", e),
                proof_path: None,
                witness_elapsed_ms: 0,
                proof_elapsed_ms: 0,
                total_elapsed_ms: total_elapsed,
            }))
        }
    }
}
