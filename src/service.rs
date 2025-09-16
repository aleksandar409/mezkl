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
    debug_handler,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::Semaphore;
use tower_http::cors::CorsLayer;
use log::{info, error, debug, warn};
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
    pub circuit: GraphCircuit,
    pub pk: halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>,
    pub vk: Option<halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>>,
    pub params: halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>,
}

/// Global state containing multiple models
#[derive(Debug)]
struct GlobalState {
    /// HashMap of model name to model data
    pub models: HashMap<String, ModelData>,
}

/// Global service state shared across all requests
#[derive(Clone, Debug)]
pub struct ServiceState {
    /// Semaphore for controlling concurrent requests
    pub semaphore: Arc<Semaphore>,
    /// Maximum number of concurrent requests allowed
    pub max_concurrent: usize,
    /// Statistics tracking for the service
    pub stats: Arc<Mutex<ServiceStats>>,
}

/// Request structure for proof generation
#[derive(Debug, Deserialize)]
pub struct ProveRequest {
    /// Model type to use for proof generation
    pub model_type: String,
    /// Path to the witness file
    pub witness_path: PathBuf,
    /// Path where the proof will be saved
    pub proof_path: PathBuf,
    /// Optional check mode for circuit validation
    pub check_mode: Option<String>,
    /// Optional proof type specification
    pub proof_type: Option<String>,
    /// Optional transcript type for the proof
    pub transcript_type: Option<String>,
}

/// Response structure for proof generation requests
#[derive(Debug, Serialize)]
pub struct ProveResponse {
    /// Whether the proof generation was successful
    pub success: bool,
    /// Human-readable message about the result
    pub message: String,
    /// Path to the generated proof file (if successful)
    pub proof_path: Option<String>,
    /// Time taken to generate the proof in milliseconds
    pub elapsed_ms: u64,
}

/// Request structure for witness generation
#[derive(Debug, Deserialize)]
pub struct GenWitnessRequest {
    /// Model type to use for witness generation
    pub model_type: String,
    /// Path to the input data file (JSON format)
    pub data_path: PathBuf,
    /// Optional output path where the witness will be saved
    pub output_path: Option<PathBuf>,
}

/// Request structure for combined witness + proof generation
#[derive(Debug, Deserialize)]
pub struct GenWitnessAndProveRequest {
    /// Model type to use for witness and proof generation
    pub model_type: String,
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

/// Response structure for witness generation requests
#[derive(Debug, Serialize)]
pub struct GenWitnessResponse {
    /// Whether the witness generation was successful
    pub success: bool,
    /// Human-readable message about the result
    pub message: String,
    /// Path to the generated witness file (if successful and saved)
    pub witness_path: Option<String>,
    /// Time taken to generate the witness in milliseconds
    pub elapsed_ms: u64,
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
    /// Service uptime in seconds
    pub uptime_seconds: u64,
    /// Total number of requests processed
    pub total_requests: u64,
    /// Number of currently active requests
    pub active_requests: usize,
    /// Available models
    pub available_models: Vec<String>,
}

/// Statistics tracking for the service
#[derive(Debug)]
pub struct ServiceStats {
    /// When the service started
    pub start_time: std::time::Instant,
    /// Total number of requests processed
    pub total_requests: std::sync::atomic::AtomicU64,
}

impl ServiceStats {
    /// Creates a new ServiceStats instance
    pub fn new() -> Self {
        Self {
            start_time: std::time::Instant::now(),
            total_requests: std::sync::atomic::AtomicU64::new(0),
        }
    }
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

/// Modified prove function that uses pre-loaded PK and params (optimized for service)
fn prove_with_preloaded_pk(
    data_path: PathBuf,
    mut circuit: GraphCircuit,
    pk: &halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>,
    params: &halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>,
    proof_path: Option<PathBuf>,
    proof_type: ProofType,
    check_mode: CheckMode,
) -> Result<Snark<Fr, G1Affine>, Box<dyn std::error::Error>> {
    let data = GraphWitness::from_path(data_path)?;

    circuit.load_graph_witness(&data)?;

    let pretty_public_inputs = circuit.pretty_public_inputs(&data)?;
    let public_inputs = circuit.prepare_public_inputs(&data)?;

    let circuit_settings = circuit.settings().clone();

    let strategy: StrategyType = proof_type.into();
    let transcript: TranscriptType = proof_type.into();
    let proof_split_commits: Option<ProofSplitCommit> = data.into();

    let commitment = circuit_settings.run_args.commitment.into();
    
    // info!("[SERVICE PROVE] Starting proof generation: logrows={}, commitment={:?}, strategy={:?}, transcript={:?}", 
    //       circuit_settings.run_args.logrows, commitment, strategy, transcript);
    // info!("[SERVICE PROVE] SRS params: k={}, n={}", params.k(), params.n());
    // info!("[SERVICE PROVE] PK vk: num_instance_columns={}", pk.get_vk().cs().num_instance_columns());
    
    // Log detailed circuit parameters
    // info!("[SERVICE PROVE] Circuit settings: logrows={}, commitment={:?}", 
    //       circuit_settings.run_args.logrows, circuit_settings.run_args.commitment);
    // info!("[SERVICE PROVE] Circuit input_visibility: {:?}", circuit_settings.run_args.input_visibility);
    // info!("[SERVICE PROVE] Circuit output_visibility: {:?}", circuit_settings.run_args.output_visibility);
    // info!("[SERVICE PROVE] Circuit param_visibility: {:?}", circuit_settings.run_args.param_visibility);
    // info!("[SERVICE PROVE] Circuit available_col_size: {}", circuit_settings.available_col_size());
    // info!("[SERVICE PROVE] Circuit module_requires_fixed: {}", circuit_settings.module_requires_fixed());
    // info!("[SERVICE PROVE] Circuit requires_dynamic_lookup: {}", circuit_settings.requires_dynamic_lookup());
    // info!("[SERVICE PROVE] Circuit requires_shuffle: {}", circuit_settings.requires_shuffle());
    // info!("[SERVICE PROVE] Circuit module_requires_polycommit: {}", circuit_settings.module_requires_polycommit());
    
    // creates and verifies the proof using pre-loaded PK and params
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
                    circuit,
                    vec![public_inputs],
                    params,
                    pk,
                    check_mode,
                    commitment,
                    transcript,
                    proof_split_commits,
                    None,
                ),
                StrategyType::Accum => {
                    let protocol = Some(compile(
                        params,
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
                        circuit,
                        vec![public_inputs],
                        params,
                        pk,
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
            return Err("IPA commitment scheme not supported in service mode".into());
        }
    }?;

    snark.pretty_public_inputs = pretty_public_inputs;

    if let Some(proof_path) = proof_path {
        snark.save(&proof_path)?;
    }

    Ok(snark)
}

/// Optimized witness generation function using preloaded data
async fn gen_witness_with_preloaded_data(
    circuit: &GraphCircuit,
    vk: Option<&halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>>,
    srs: Option<&halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>>,
    data_path: PathBuf,
    output_path: Option<PathBuf>,
) -> Result<GraphWitness, Box<dyn std::error::Error>> {
    use crate::graph::input::GraphData;
    use crate::circuit::region::RegionSettings;
    use crate::Commitments;
    use halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme;
    use halo2curves::bn256::Bn256;
    use instant::Instant;
    
    let start_time = Instant::now();
    
    info!("Generating witness with preloaded data from file: {:?}", data_path);
    
    // Load input data from file
    let graph_data = GraphData::from_path(data_path)?;
    
    // Get settings from pre-loaded circuit - no file I/O needed
    let settings = circuit.settings().clone();
    
    // Clone the circuit for processing
    let mut circuit_clone = circuit.clone();
    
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
        if let Some(srs) = srs {
            match Commitments::from(settings.run_args.commitment) {
                Commitments::KZG => {
                    circuit_clone.forward::<KZGCommitmentScheme<_>>(
                        &mut input,
                        vk,
                        Some(srs), // Use pre-loaded SRS
                        region_settings,
                    )?
                }
                Commitments::IPA => {
                    // For IPA, we would need IPA SRS parameters
                    return Err("IPA commitment scheme not supported in preloaded witness mode".into());
                }
            }
        } else {
            warn!("SRS for poly commit does not exist (will be ignored)");
            circuit_clone.forward::<KZGCommitmentScheme<Bn256>>(
                &mut input,
                vk,
                None,
                region_settings,
            )?
        }
    } else {
        circuit_clone.forward::<KZGCommitmentScheme<Bn256>>(
            &mut input,
            vk,
            None,
            region_settings,
        )?
    };
    
    // Save witness if output path provided
    if let Some(output_path) = output_path {
        witness.save(output_path)?;
    }
    
    let elapsed = start_time.elapsed();
    info!("Witness generation with preloaded data completed in {:?}", elapsed);
    
    Ok(witness)
}

/// Combined witness generation and proof generation function (optimized - no witness file I/O)
async fn gen_witness_and_prove_with_preloaded_data(
    circuit: &GraphCircuit,
    pk: &halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>,
    vk: Option<&halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>>,
    srs: &halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>,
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
    let mut circuit_clone = circuit.clone();
    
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
        if let Some(srs) = Some(srs) {
            match Commitments::from(settings.run_args.commitment) {
                Commitments::KZG => {
                    circuit_clone.forward::<KZGCommitmentScheme<_>>(
                        &mut input,
                        vk,
                        Some(srs), // Use pre-loaded SRS
                        region_settings,
                    )?
                }
                Commitments::IPA => {
                    // For IPA, we would need IPA SRS parameters
                    return Err("IPA commitment scheme not supported in preloaded witness mode".into());
                }
            }
        } else {
            warn!("SRS for poly commit does not exist (will be ignored)");
            circuit_clone.forward::<KZGCommitmentScheme<Bn256>>(
                &mut input,
                vk,
                None,
                region_settings,
            )?
        }
    } else {
        circuit_clone.forward::<KZGCommitmentScheme<Bn256>>(
            &mut input,
            vk,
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
                    srs,
                    pk,
                    check_mode,
                    commitment,
                    transcript,
                    proof_split_commits,
                    None,
                ),
                StrategyType::Accum => {
                    let protocol = Some(compile(
                        srs,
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
                        srs,
                        pk,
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
    info!("Loading configuration from {:?}", config_path);
    let config = load_config(&config_path)?;
    
    let host = config.service.host.clone();
    let port = config.service.port;
    let max_concurrent = config.service.max_concurrent;
    
    info!("Starting ezkl service on {}:{}", host, port);
    
    // Set GPU device FIRST to ensure proper context initialization
    #[cfg(feature = "gpu-accelerated")]
    {
        info!("Setting GPU device for service initialization...");
        crate::execute::set_device();
    }
    
    // Load all models (SRS and PKs with GPU context available)
    let mut models = HashMap::new();
    
    for model_config in &config.models {
        info!("Loading model: {}", model_config.name);
        
        // Expand tilde in paths
        let circuit_path = expand_tilde(&model_config.circuit_path);
        let pk_path = expand_tilde(&model_config.pk_path);
        let srs_path = expand_tilde(&model_config.srs_path);
        let vk_path = model_config.vk_path.as_ref().map(|p| expand_tilde(p));
        
        // Check if files exist
        if !circuit_path.exists() {
            warn!("Circuit file not found for model {}: {:?}", model_config.name, circuit_path);
            continue;
        }
        if !pk_path.exists() {
            warn!("PK file not found for model {}: {:?}", model_config.name, pk_path);
            continue;
        }
        if !srs_path.exists() {
            warn!("SRS file not found for model {}: {:?}", model_config.name, srs_path);
            continue;
        }
        if let Some(ref vk_path) = vk_path {
            if !vk_path.exists() {
                warn!("VK file not found for model {}: {:?}", model_config.name, vk_path);
                continue;
            }
        }
        
        // Load the circuit
        let circuit = match GraphCircuit::load(circuit_path) {
            Ok(c) => c,
            Err(e) => {
                warn!("Failed to load circuit for model {}: {}", model_config.name, e);
                continue;
            }
        };
        
        // Load SRS parameters with proper logrows and commitment
        let logrows = circuit.settings().run_args.logrows;
        let commitment = circuit.settings().run_args.commitment.into();
        
        // info!("[SERVICE] Loading SRS for model {}: srs_path={:?}, logrows={}, commitment={:?}", 
        //       model_config.name, srs_path, logrows, commitment);
        
        let params: halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256> = match crate::execute::load_params_prover::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>>(
            Some(srs_path),
            logrows,
            commitment,
        ) {
            Ok(p) => {
                // info!("[SERVICE] SRS loaded successfully: k={}, n={}", p.k(), p.n());
                p
            },
            Err(e) => {
                warn!("Failed to load SRS for model {}: {}", model_config.name, e);
                continue;
            }
        };
        
        // Load proving key
        let pk = match load_pk::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>, GraphCircuit>(
            pk_path,
            circuit.settings().clone(),
        ) {
            Ok(pk) => pk,
            Err(e) => {
                warn!("Failed to load PK for model {}: {}", model_config.name, e);
                continue;
            }
        };
        
        // Load verification key if provided
        let vk = if let Some(vk_path) = vk_path {
            match crate::pfsys::load_vk::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>, GraphCircuit>(
                vk_path,
                circuit.settings().clone(),
            ) {
                Ok(vk) => {
                    info!("VK loaded successfully for model {}", model_config.name);
                    Some(vk)
                },
                Err(e) => {
                    warn!("Failed to load VK for model {}: {}", model_config.name, e);
                    None
                }
            }
        } else {
            info!("No VK path provided for model {}", model_config.name);
            None
        };
        
        models.insert(model_config.name.clone(), ModelData {
            circuit,
            pk,
            vk,
            params,
        });
        
        info!("Model {} loaded successfully!", model_config.name);
    }
    
    if models.is_empty() {
        return Err("No models were successfully loaded".into());
    }
    
    info!("Successfully loaded {} models: {:?}", models.len(), models.keys().collect::<Vec<_>>());
    
    // Initialize global state
    let global_state = Arc::new(Mutex::new(GlobalState { models }));
    GLOBAL_STATE.set(global_state).expect("Failed to set global state");
    
    // Create service state
    let state = ServiceState {
        semaphore: Arc::new(Semaphore::new(max_concurrent)),
        max_concurrent,
        stats: Arc::new(Mutex::new(ServiceStats::new())),
    };

    // Create router
    let app = Router::new()
        .route("/prove", post(prove_handler))
        .route("/gen-witness", post(gen_witness_handler))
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


async fn prove_handler(
    State(state): State<ServiceState>,
    Json(request): Json<ProveRequest>,
) -> Result<Json<ProveResponse>, (StatusCode, String)> {
    let start_time = std::time::Instant::now();
    
    // Acquire semaphore permit for concurrency control
    let _permit = state.semaphore.acquire().await.map_err(|_| {
        error!("Failed to acquire semaphore permit");
        (StatusCode::SERVICE_UNAVAILABLE, "Service unavailable".to_string())
    })?;
    
    // Increment request counter
    {
        let stats = state.stats.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock stats".to_string()))?;
        stats.total_requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    
    debug!("Processing prove request for model: {}", request.model_type);
    
    // Parse options
    let check_mode = match request.check_mode.as_deref() {
        Some("safe") => CheckMode::SAFE,
        Some("unsafe") => CheckMode::UNSAFE,
        _ => CheckMode::UNSAFE,
    };
    
    // Parse proof type
    let proof_type = match request.proof_type.as_deref() {
        Some("for-aggr") => ProofType::ForAggr,
        _ => ProofType::Single,
    };
    
    // Get global state
    let global_state = GLOBAL_STATE.get().expect("Global state not initialized");
    let global_guard = global_state.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock global state".to_string()))?;
    
    // Get the specific model data
    let model_data = global_guard.models.get(&request.model_type);
    if model_data.is_none() {
        let available_models: Vec<_> = global_guard.models.keys().collect();
        warn!("Model '{}' not found. Available models: {:?}", request.model_type, available_models);
        return Err((StatusCode::BAD_REQUEST, format!("Model '{}' not found. Available models: {:?}", request.model_type, available_models)));
    }
    let model_data = model_data.unwrap();
    
    // Use the correct model data for proof generation
    let result = prove_with_preloaded_pk(
        request.witness_path.clone(),
        model_data.circuit.clone(),
        &model_data.pk,
        &model_data.params,
        Some(request.proof_path.clone()),
        proof_type,
        check_mode,
    );
    
    match result {
        Ok(_) => {
            let elapsed = start_time.elapsed().as_millis() as u64;
            info!("Proof generated successfully for model {} in {}ms", request.model_type, elapsed);
            
            Ok(Json(ProveResponse {
                success: true,
                message: format!("Proof generated successfully for model {}", request.model_type),
                proof_path: Some(request.proof_path.to_string_lossy().to_string()),
                elapsed_ms: elapsed,
            }))
        }
        Err(e) => {
            let elapsed = start_time.elapsed().as_millis() as u64;
            error!("Proof generation failed for model {}: {} (took {}ms)", request.model_type, e, elapsed);
            
            Ok(Json(ProveResponse {
                success: false,
                message: format!("Proof generation failed for model {}: {}", request.model_type, e),
                proof_path: None,
                elapsed_ms: elapsed,
            }))
        }
    }
}

async fn health_handler(
    State(state): State<ServiceState>,
) -> Result<Json<HealthResponse>, (StatusCode, String)> {
    let uptime = {
        let stats = state.stats.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock stats".to_string()))?;
        stats.start_time.elapsed().as_secs()
    };
    let total_requests = {
        let stats = state.stats.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock stats".to_string()))?;
        stats.total_requests.load(std::sync::atomic::Ordering::Relaxed)
    };
    let active_requests = state.semaphore.available_permits();
    
    // Get available models
    let available_models = if let Some(global_state) = GLOBAL_STATE.get() {
        if let Ok(guard) = global_state.lock() {
            guard.models.keys().cloned().collect()
        } else {
            vec![]
        }
    } else {
        vec![]
    };
    
    Ok(Json(HealthResponse {
        status: "healthy".to_string(),
        uptime_seconds: uptime,
        total_requests,
        active_requests: state.max_concurrent - active_requests,
        available_models,
    }))
}

#[debug_handler]
async fn gen_witness_handler(
    State(state): State<ServiceState>,
    Json(request): Json<GenWitnessRequest>,
) -> Result<Json<GenWitnessResponse>, (StatusCode, String)> {
    let start_time = std::time::Instant::now();
    
    // Acquire semaphore permit for concurrency control
    let _permit = state.semaphore.acquire().await.map_err(|_| {
        error!("Failed to acquire semaphore permit");
        (StatusCode::SERVICE_UNAVAILABLE, "Service unavailable".to_string())
    })?;
    
    
    // Get global state and clone the model data to avoid holding the lock across await
    let model_data = {
        let global_state = GLOBAL_STATE.get().expect("Global state not initialized");
        let global_guard = global_state.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock global state".to_string()))?;
        
        // Get the specific model data
        let model_data = global_guard.models.get(&request.model_type);
        if model_data.is_none() {
            let available_models: Vec<_> = global_guard.models.keys().collect();
            warn!("Model '{}' not found. Available models: {:?}", request.model_type, available_models);
            return Err((StatusCode::BAD_REQUEST, format!("Model '{}' not found. Available models: {:?}", request.model_type, available_models)));
        }
        
        // Clone the model data so we can drop the lock before await
        model_data.unwrap().clone()
    };
    
    // Use the optimized witness generation with preloaded data
    let result = gen_witness_with_preloaded_data(
        &model_data.circuit,
        model_data.vk.as_ref(),
        Some(&model_data.params),
        request.data_path.clone(),
        request.output_path.clone(),
    ).await;
    
    match result {
        Ok(_) => {
            let elapsed = start_time.elapsed().as_millis() as u64;
            info!("Witness generated successfully for model {} in {}ms", request.model_type, elapsed);
            
            Ok(Json(GenWitnessResponse {
                success: true,
                message: format!("Witness generated successfully for model {}", request.model_type),
                witness_path: request.output_path.map(|p| p.to_string_lossy().to_string()),
                elapsed_ms: elapsed,
            }))
        }
        Err(e) => {
            let elapsed = start_time.elapsed().as_millis() as u64;
            error!("Witness generation failed for model {}: {} (took {}ms)", request.model_type, e, elapsed);
            
            Ok(Json(GenWitnessResponse {
                success: false,
                message: format!("Witness generation failed for model {}: {}", request.model_type, e),
                witness_path: None,
                elapsed_ms: elapsed,
            }))
        }
    }
}

#[debug_handler]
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
    
    debug!("Processing gen-witness-and-prove request for model: {} with data file: {:?}", request.model_type, request.data_path);
    
    // Parse options
    let check_mode = match request.check_mode.as_deref() {
        Some("safe") => CheckMode::SAFE,
        Some("unsafe") => CheckMode::UNSAFE,
        _ => CheckMode::UNSAFE,
    };
    
    // Parse proof type
    let proof_type = match request.proof_type.as_deref() {
        Some("for-aggr") => ProofType::ForAggr,
        _ => ProofType::Single,
    };
    
    // Get global state and clone the model data to avoid holding the lock across await
    let model_data = {
        let global_state = GLOBAL_STATE.get().expect("Global state not initialized");
        let global_guard = global_state.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Failed to lock global state".to_string()))?;
        
        // Get the specific model data
        let model_data = global_guard.models.get(&request.model_type);
        if model_data.is_none() {
            let available_models: Vec<_> = global_guard.models.keys().collect();
            warn!("Model '{}' not found. Available models: {:?}", request.model_type, available_models);
            return Err((StatusCode::BAD_REQUEST, format!("Model '{}' not found. Available models: {:?}", request.model_type, available_models)));
        }
        
        // Clone the model data so we can drop the lock before await
        model_data.unwrap().clone()
    };
    
    // Use the optimized combined witness + proof generation with preloaded data
    let result = gen_witness_and_prove_with_preloaded_data(
        &model_data.circuit,
        &model_data.pk,
        model_data.vk.as_ref(),
        &model_data.params,
        request.data_path.clone(),
        request.proof_path.clone(),
        proof_type,
        check_mode,
    ).await;
    
    match result {
        Ok((_witness, _snark)) => {
            let total_elapsed = total_start_time.elapsed().as_millis() as u64;
            info!("Witness and proof generated successfully for model {} in {}ms", request.model_type, total_elapsed);
            
            Ok(Json(GenWitnessAndProveResponse {
                success: true,
                message: format!("Witness and proof generated successfully for model {}", request.model_type),
                proof_path: Some(request.proof_path.to_string_lossy().to_string()),
                witness_elapsed_ms: 0, // We don't track individual times in the response for now
                proof_elapsed_ms: 0,   // We don't track individual times in the response for now
                total_elapsed_ms: total_elapsed,
            }))
        }
        Err(e) => {
            let total_elapsed = total_start_time.elapsed().as_millis() as u64;
            error!("Witness and proof generation failed for model {}: {} (took {}ms)", request.model_type, e, total_elapsed);
            
            Ok(Json(GenWitnessAndProveResponse {
                success: false,
                message: format!("Witness and proof generation failed for model {}: {}", request.model_type, e),
                proof_path: None,
                witness_elapsed_ms: 0,
                proof_elapsed_ms: 0,
                total_elapsed_ms: total_elapsed,
            }))
        }
    }
}
