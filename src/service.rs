use crate::pfsys::{load_pk, TranscriptType};
use crate::pfsys::srs::load_srs_prover;
use crate::graph::{GraphCircuit, GraphWitness};
use crate::circuit::CheckMode;
use axum::{
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{post, get},
    Router,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::Semaphore;
use tower_http::cors::CorsLayer;
use log::{info, error, debug};
use dirs;

#[derive(Debug, Clone)]
pub struct ServiceState {
    pub semaphore: Arc<Semaphore>,
    pub max_concurrent: usize,
    pub stats: Arc<Mutex<ServiceStats>>,
}

static GLOBAL_STATE: OnceLock<Arc<Mutex<GlobalState>>> = OnceLock::new();

#[derive(Debug)]
struct GlobalState {
    pub circuit: GraphCircuit,
    pub pk: halo2_proofs::plonk::ProvingKey<halo2curves::bn256::G1Affine>,
    pub params: halo2_proofs::poly::kzg::commitment::ParamsKZG<halo2curves::bn256::Bn256>,
}

#[derive(Debug, Deserialize)]
pub struct ProveRequest {
    pub witness_path: PathBuf,
    pub proof_path: PathBuf,
    pub check_mode: Option<String>,
    pub proof_type: Option<String>,
    pub transcript_type: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ProveResponse {
    pub success: bool,
    pub message: String,
    pub proof_path: Option<String>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub uptime_seconds: u64,
    pub total_requests: u64,
    pub active_requests: usize,
}

#[derive(Debug)]
pub struct ServiceStats {
    pub start_time: std::time::Instant,
    pub total_requests: std::sync::atomic::AtomicU64,
}

impl ServiceStats {
    fn new() -> Self {
        Self {
            start_time: std::time::Instant::now(),
            total_requests: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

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
    let addr = format!("{}:{}", host, port).parse()?;
    info!("Server listening on {}", addr);
    
    axum::Server::bind(&addr)
        .serve(app.into_make_service())
        .await?;
    
    Ok(())
}

#[axum::debug_handler]
async fn prove_handler(
    State(state): State<ServiceState>,
    Json(request): Json<ProveRequest>,
) -> Result<Json<ProveResponse>, StatusCode> {
    let stats = state.stats.lock().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let start_time = std::time::Instant::now();
    
    // Acquire semaphore permit for concurrency control
    let _permit = state.semaphore.acquire().await.map_err(|_| {
        error!("Failed to acquire semaphore permit");
        StatusCode::SERVICE_UNAVAILABLE
    })?;
    
    // Increment request counter
    stats.total_requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    
    debug!("Processing prove request: {:?}", request);
    
    // Load witness
    let witness = GraphWitness::from_path(request.witness_path.clone()).map_err(|e| {
        error!("Failed to load witness: {}", e);
        StatusCode::BAD_REQUEST
    })?;
    
    // Parse options
    let check_mode = match request.check_mode.as_deref() {
        Some("safe") => CheckMode::SAFE,
        Some("unsafe") => CheckMode::UNSAFE,
        _ => CheckMode::UNSAFE,
    };
    
    let transcript_type = match request.transcript_type.as_deref() {
        Some("poseidon") => TranscriptType::Poseidon,
        _ => TranscriptType::EVM,
    };
    
    // Get global state
    let global_state = GLOBAL_STATE.get().expect("Global state not initialized");
    let global_guard = global_state.lock().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    
    // Load the circuit and witness
    let mut circuit = global_guard.circuit.clone();
    circuit.load_graph_witness(&witness).map_err(|e| {
        error!("Failed to load graph witness: {}", e);
        StatusCode::BAD_REQUEST
    })?;
    
    // Prepare public inputs
    let public_inputs = circuit.prepare_public_inputs(&witness).map_err(|e| {
        error!("Failed to prepare public inputs: {}", e);
        StatusCode::BAD_REQUEST
    })?;
    
    // Create proof using the loaded pk and params
    let result = crate::pfsys::create_proof_circuit::<
        halo2_proofs::poly::kzg::commitment::KZGCommitmentScheme<halo2curves::bn256::Bn256>,
        GraphCircuit,
        halo2_proofs::poly::kzg::multiopen::ProverSHPLONK<halo2curves::bn256::Bn256>,
        halo2_proofs::poly::kzg::multiopen::VerifierSHPLONK<halo2curves::bn256::Bn256>,
        halo2_proofs::poly::kzg::strategy::SingleStrategy<_>,
        _,
        snark_verifier::system::halo2::transcript::evm::EvmTranscript<_, _, _, _>,
        snark_verifier::system::halo2::transcript::evm::EvmTranscript<_, _, _, _>,
    >(
        circuit,
        vec![public_inputs],
        &global_guard.params,
        &global_guard.pk,
        check_mode,
        crate::Commitments::KZG,
        transcript_type,
        None, // split
        None, // protocol
    );
    
    match result {
        Ok(snark) => {
            // Save the proof to the requested path
            snark.save(&request.proof_path).map_err(|e| {
                error!("Failed to save proof: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
            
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

#[axum::debug_handler]
async fn health_handler(
ll
    State(state): State<ServiceState>,
) -> Result<Json<HealthResponse>, StatusCode> {
    let stats = state.stats.lock().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let uptime = stats.start_time.elapsed().as_secs();
    let total_requests = stats.total_requests.load(std::sync::atomic::Ordering::Relaxed);
    let active_requests = state.semaphore.available_permits();
    
    Ok(Json(HealthResponse {
        status: "healthy".to_string(),
        uptime_seconds: uptime,
        total_requests,
        active_requests: state.max_concurrent - active_requests,
    }))
}
