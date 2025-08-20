use crate::pfsys::{load_pk, TranscriptType, ProofType, StrategyType, create_proof_circuit, ProofSplitCommit};
use crate::pfsys::srs::load_srs_prover;
use crate::pfsys::evm::aggregation_kzg::PoseidonTranscript;
use crate::graph::{GraphCircuit, GraphWitness};
use crate::circuit::CheckMode;
use crate::Commitments;
use crate::pfsys::Snark;
use halo2curves::bn256::{Bn256, Fr, G1Affine};
use halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme;
use halo2_proofs::poly::kzg::multiopen::{ProverSHPLONK, VerifierSHPLONK};
use halo2_proofs::poly::kzg::strategy::{SingleStrategy as KZGSingleStrategy, AccumulatorStrategy as KZGAccumulatorStrategy};
use halo2_proofs::poly::ipa::commitment::IPACommitmentScheme;
use halo2_proofs::poly::ipa::multiopen::{ProverIPA, VerifierIPA};
use halo2_proofs::poly::ipa::strategy::{SingleStrategy as IPASingleStrategy, AccumulatorStrategy as IPAAccumulatorStrategy};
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
use log::{info, error, debug};
use dirs;
use tokio::net::TcpListener;

/// Default path for the compiled circuit
pub const DEFAULT_COMPILED_CIRCUIT: &str = "compiled_circuit.json";
/// Default path for the proving key
pub const DEFAULT_PK: &str = "pk.key";

/// Global state for the service
static GLOBAL_STATE: OnceLock<Arc<Mutex<GlobalState>>> = OnceLock::new();

/// Global state containing circuit and proving key
#[derive(Debug)]
struct GlobalState {
    /// The compiled circuit
    pub circuit: GraphCircuit,
    /// The proving key
    pub pk: halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>,
    /// The SRS parameters
    pub params: halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>,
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

/// Starts the HTTP service for proof generation
///
/// # Arguments
/// * `compiled_circuit_path` - Path to the compiled circuit file
/// * `pk_path` - Path to the proving key file
/// * `srs_path` - Optional path to the SRS file
/// * `host` - Host address to bind to
/// * `port` - Port number to bind to
/// * `max_concurrent` - Maximum number of concurrent requests
///
/// # Returns
/// Returns a Result indicating success or failure
pub async fn start_service(
    compiled_circuit_path: PathBuf,
    pk_path: PathBuf,
    srs_path: Option<PathBuf>,
    host: String,
    port: u16,
    max_concurrent: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    info!("Starting ezkl service on {}:{}", host, port);
    
    // Load the circuit
    info!("Loading compiled circuit from {:?}", compiled_circuit_path);
    let circuit = GraphCircuit::load(compiled_circuit_path)?;
    
    // Load SRS parameters
    let params = if let Some(srs_path) = srs_path {
        load_srs_prover::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>>(srs_path)?
    } else {
        // Use default SRS path
        let default_srs_path = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".ezkl")
            .join("srs")
            .join("kzg17.srs");
        load_srs_prover::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>>(default_srs_path)?
    };
    
    // Load proving key (this will be cached in memory)
    info!("Loading proving key from {:?}", pk_path);
    let pk = load_pk::<halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>, GraphCircuit>(
        pk_path,
        circuit.settings().clone(),
    )?;
    
    info!("Proving key loaded successfully! Service ready to accept requests.");
    
    // Initialize global state
    let global_state = Arc::new(Mutex::new(GlobalState {
        circuit,
        pk,
        params,
    }));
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
    
    debug!("Processing prove request: {:?}", request);
    
    // Load witness
    let witness = GraphWitness::from_path(request.witness_path.clone()).map_err(|e| {
        error!("Failed to load witness: {}", e);
        (StatusCode::BAD_REQUEST, format!("Failed to load witness: {}", e))
    })?;
    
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
    
    // Use the optimized prove function with pre-loaded PK and params
    let result = prove_with_preloaded_pk(
        request.witness_path.clone(),
        global_guard.circuit.clone(),
        &global_guard.pk,
        &global_guard.params,
        Some(request.proof_path.clone()),
        proof_type,
        check_mode,
    );
    
    match result {
        Ok(_) => {
            let elapsed = start_time.elapsed().as_millis() as u64;
            info!("Proof generated successfully in {}ms", elapsed);
            
            Ok(Json(ProveResponse {
                success: true,
                message: "Proof generated successfully".to_string(),
                proof_path: Some(request.proof_path.to_string_lossy().to_string()),
                elapsed_ms: elapsed,
            }))
        }
        Err(e) => {
            let elapsed = start_time.elapsed().as_millis() as u64;
            error!("Proof generation failed: {} (took {}ms)", e, elapsed);
            
            Ok(Json(ProveResponse {
                success: false,
                message: format!("Proof generation failed: {}", e),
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
    
    Ok(Json(HealthResponse {
        status: "healthy".to_string(),
        uptime_seconds: uptime,
        total_requests,
        active_requests: state.max_concurrent - active_requests,
    }))
}
