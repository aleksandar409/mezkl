use super::errors::GraphError;
use super::extract_const_quantized_values;
use super::node::*;
use super::vars::*;
use super::GraphSettings;
use crate::circuit::hybrid::HybridOp;
use crate::circuit::region::ConstantsMap;
use crate::circuit::region::RegionCtx;
use crate::circuit::region::RegionSettings;
use crate::circuit::table::Range;
use crate::circuit::Input;
use crate::circuit::InputType;
use crate::circuit::Unknown;
use crate::fieldutils::IntegerRep;
use crate::tensor::ValType;
use crate::{
    circuit::{lookup::LookupOp, BaseConfig as PolyConfig, CheckMode, Op},
    tensor::{Tensor, ValTensor},
    RunArgs,
};
use halo2curves::bn256::Fr as Fp;

#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use super::input::GraphData;
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use colored::Colorize;
use halo2_proofs::{
    circuit::{Layouter, Value},
    plonk::ConstraintSystem,
};
use halo2curves::ff::Field;
use itertools::Itertools;
use log::error;
use log::{debug, info, trace};
use serde::Deserialize;
use serde::Serialize;
use std::collections::BTreeMap;
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use tabled::Table;
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use tract_onnx;
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use tract_onnx::prelude::{
    Framework, Graph, InferenceFact, InferenceModelExt, SymbolValues, TypedFact, TypedOp,
};
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use tract_onnx::tract_core::internal::DatumType;
#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
use tract_onnx::tract_hir::ops::scan::Scan;
use unzip_n::unzip_n;

unzip_n!(pub 3);

#[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
type TractResult = (Graph<TypedFact, Box<dyn TypedOp>>, SymbolValues);
/// The result of a forward pass.
#[derive(Clone, Debug)]
pub struct ForwardResult {
    /// The outputs of the forward pass.
    pub outputs: Vec<Tensor<Fp>>,
    /// The maximum value of any input to a lookup operation.
    pub max_lookup_inputs: IntegerRep,
    /// The minimum value of any input to a lookup operation.
    pub min_lookup_inputs: IntegerRep,
    /// The max range check size
    pub max_range_size: IntegerRep,
}

impl From<DummyPassRes> for ForwardResult {
    fn from(res: DummyPassRes) -> Self {
        Self {
            outputs: res.outputs,
            max_lookup_inputs: res.max_lookup_inputs,
            min_lookup_inputs: res.min_lookup_inputs,
            max_range_size: res.max_range_size,
        }
    }
}

/// A circuit configuration for the entirety of a model loaded from an Onnx file.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// The base configuration for the circuit
    pub base: PolyConfig<Fp>,
    /// A wrapper for holding all columns that will be assigned to by the model
    pub vars: ModelVars<Fp>,
}

/// Representation of execution graph
pub type NodeGraph = BTreeMap<usize, NodeType>;

/// A struct for loading from an Onnx file and converting a computational graph to a circuit.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DummyPassRes {
    /// number of rows use
    pub num_rows: usize,
    /// num dynamic lookups
    pub num_dynamic_lookups: usize,
    /// max dynamic lookup input len
    pub max_dynamic_input_len: usize,
    /// dynamic lookup col size
    pub dynamic_lookup_col_coord: usize,
    /// num shuffles
    pub num_shuffles: usize,
    /// shuffle
    pub shuffle_col_coord: usize,
    /// linear coordinate
    pub linear_coord: usize,
    /// total const size
    pub total_const_size: usize,
    /// lookup ops
    pub lookup_ops: HashSet<LookupOp>,
    /// range checks
    pub range_checks: HashSet<Range>,
    /// max lookup inputs
    pub max_lookup_inputs: IntegerRep,
    /// min lookup inputs
    pub min_lookup_inputs: IntegerRep,
    /// min range check
    pub max_range_size: IntegerRep,
    /// outputs
    pub outputs: Vec<Tensor<Fp>>,
}

/// Circuit structure cache for optimization
#[derive(Clone, Debug, Default)]
pub struct CircuitStructureCache {
    /// Cached node processing order
    pub node_order: Vec<usize>,
    /// Cached constraint patterns for each node
    pub constraint_patterns: BTreeMap<usize, ConstraintPattern>,
    /// Cached region allocation info
    pub region_allocation: BTreeMap<usize, RegionInfo>,
    /// Whether cache is valid
    pub is_valid: bool,
    /// Cached computed field element values from witness generation (for reuse during prove)
    /// Maps node_idx -> Vec<Tensor<Fp>> of computed outputs
    /// This avoids recomputation during proving when witness and prove are combined
    pub cached_values: Option<BTreeMap<usize, Vec<Tensor<Fp>>>>,
    /// Cached visibility for each cached value (maps node_idx -> Vec<Visibility>)
    pub cached_visibility: Option<BTreeMap<usize, Vec<Visibility>>>,
    /// Whether to use cached values during layout (enabled for combined witness+prove operations)
    pub use_cached_values: bool,
    /// Synthesis pass counter - Halo2 synthesizes circuits twice (0=shape pass, 1=assignment pass)
    /// We only use cached values during the second pass to avoid conflicts with shape determination
    pub synthesis_pass_count: usize,
}

/// Pattern information for cached circuit constraints
#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintPattern {
    /// Type of the node operation
    pub node_type: String,
    /// Input tensor dimensions for this node
    pub input_dims: Vec<Vec<usize>>,
    /// Output tensor dimensions for this node
    pub output_dims: Vec<Vec<usize>>,
    /// Number of constraints generated for this node
    pub constraint_count: usize,
}

/// Region allocation information for cached circuit structure
#[derive(Clone, Debug, PartialEq)]
pub struct RegionInfo {
    /// Unique identifier for the region
    pub region_id: usize,
    /// Column usage pattern for this region
    pub column_usage: Vec<usize>,
    /// Number of rows used in this region
    pub row_count: usize,
}

impl CircuitStructureCache {
    /// Creates a new empty circuit structure cache
    pub fn new() -> Self {
        Self {
            node_order: Vec::new(),
            constraint_patterns: BTreeMap::new(),
            region_allocation: BTreeMap::new(),
            is_valid: false,
            cached_values: None,
            cached_visibility: None,
            use_cached_values: false,
            synthesis_pass_count: 0,
        }
    }
    
    /// Clear cached values (called when model changes)
    pub fn clear_values(&mut self) {
        self.cached_values = None;
        self.cached_visibility = None;
        self.use_cached_values = false;
        self.synthesis_pass_count = 0;
    }
    
    /// Enable value caching for the next prove operation
    pub fn enable_value_reuse(&mut self) {
        self.use_cached_values = true;
    }
    
    /// Disable value caching
    pub fn disable_value_reuse(&mut self) {
        self.use_cached_values = false;
    }
    
    /// Check if value caching is enabled and values are available
    /// IMPORTANT: Only returns true during the SECOND synthesis pass (pass 1+)
    /// Halo2 synthesizes circuits twice: first for shape (pass 0), then for assignment (pass 1+)
    /// Cached values can only be safely used during the assignment pass
    /// Note: We check synthesis_pass_count BEFORE it's incremented in layout_nodes()
    pub fn can_reuse_values(&self) -> bool {
        let can_reuse = self.use_cached_values 
            && self.cached_values.is_some() 
            && self.synthesis_pass_count > 0;  // Pass 0 = shape (no cache), Pass 1+ = assignment (use cache)
        
        info!("*****Checking if can reuse cached values: use_cached_values = {}, cached_values.is_some() = {}, synthesis_pass = {}, can_reuse = {}", 
              self.use_cached_values, self.cached_values.is_some(), self.synthesis_pass_count, can_reuse);
        can_reuse
    }
    
    /// Reset synthesis pass counter (called after proving completes or before new prove)
    pub fn reset_synthesis_passes(&mut self) {
        info!("Resetting synthesis pass counter from {}", self.synthesis_pass_count);
        self.synthesis_pass_count = 0;
    }
    
    /// Get current synthesis pass number (0-based: 0 = first pass, 1 = second pass, etc.)
    pub fn current_synthesis_pass(&self) -> usize {
        self.synthesis_pass_count
    }
}

impl PartialEq for CircuitStructureCache {
    fn eq(&self, other: &Self) -> bool {
        // Compare structural elements only, exclude runtime caches
        self.node_order == other.node_order
            && self.constraint_patterns == other.constraint_patterns
            && self.region_allocation == other.region_allocation
            && self.is_valid == other.is_valid
        // cached_values, cached_visibility, use_cached_values, and synthesis_pass_count are intentionally excluded - they're runtime optimization caches
    }
}

/// A struct for loading from an Onnx file and converting a computational graph to a circuit.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Model {
    /// input indices
    pub graph: ParsedNodes,
    /// Defines which inputs to the model are public and private (params, inputs, outputs) using [VarVisibility].
    pub visibility: VarVisibility,
    /// Circuit structure cache for optimization
    #[serde(skip)]
    pub circuit_cache: CircuitStructureCache,
}

///
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum OutputMapping {
    ///
    Single {
        ///
        outlet: usize,
        ///
        is_state: bool,
    },
    ///
    Stacked {
        ///
        outlet: usize,
        ///
        axis: usize,
        ///
        is_state: bool,
    },
}

impl OutputMapping {
    ///
    pub fn is_state(&self) -> bool {
        match self {
            OutputMapping::Single { is_state, .. } => *is_state,
            OutputMapping::Stacked { is_state, .. } => *is_state,
        }
    }

    ///
    pub fn outlet(&self) -> usize {
        match self {
            OutputMapping::Single { outlet, .. } => *outlet,
            OutputMapping::Stacked { outlet, .. } => *outlet,
        }
    }
}

///
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum InputMapping {
    ///
    Full,
    ///
    State,
    ///
    Stacked {
        ///
        axis: usize,
        ///
        chunk: usize,
    },
}

fn number_of_iterations(mappings: &[InputMapping], dims: Vec<&[usize]>) -> usize {
    let mut number_of_iterations =
        dims.iter()
            .zip(mappings)
            .filter_map(|(dims, mapping)| match mapping {
                InputMapping::Stacked { axis, chunk } => Some(
                    // number of iterations given the dim size along the axis
                    // and the chunk size
                    (dims[*axis] + chunk - 1) / chunk,
                ),
                _ => None,
            });
    // assert all collected number of iterations are equal
    assert!(number_of_iterations.clone().all_equal());

    number_of_iterations.next().unwrap_or(1)
}

fn input_state_idx(input_mappings: &[InputMapping]) -> Vec<usize> {
    input_mappings
        .iter()
        .enumerate()
        .filter(|(_, r)| matches!(r, InputMapping::State))
        .map(|(index, _)| index)
        .collect::<Vec<_>>()
}

fn output_state_idx(output_mappings: &[Vec<OutputMapping>]) -> Vec<usize> {
    output_mappings
        .iter()
        .flatten()
        .filter_map(|x| if x.is_state() { Some(x.outlet()) } else { None })
        .collect::<Vec<_>>()
}

/// Enables model as subnode of other models
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum NodeType {
    /// A node in the model
    Node(Node),
    /// A submodel
    SubGraph {
        /// The subgraph
        model: Model,
        /// The subgraph's inputs
        inputs: Vec<Outlet>,
        /// the subgraph's idx within the parent graph
        idx: usize,
        /// output mappings
        output_mappings: Vec<Vec<OutputMapping>>,
        /// input mappings
        input_mappings: Vec<InputMapping>,
        ///
        out_dims: Vec<Vec<usize>>,
        ///
        out_scales: Vec<crate::Scale>,
    },
}

impl NodeType {
    ///
    pub fn is_lookup(&self) -> bool {
        match self {
            NodeType::Node(n) => n.opkind.is_lookup(),
            NodeType::SubGraph { .. } => false,
        }
    }
    ///
    pub fn num_uses(&self) -> usize {
        match self {
            NodeType::Node(n) => n.num_uses,
            NodeType::SubGraph { .. } => 0,
        }
    }

    /// Returns the indices of the node's inputs.
    pub fn inputs(&self) -> Vec<Outlet> {
        match self {
            NodeType::Node(n) => n.inputs.clone(),
            NodeType::SubGraph { inputs, .. } => inputs.clone(),
        }
    }

    /// Returns the dimensions of the node's output.
    pub fn out_dims(&self) -> Vec<Vec<usize>> {
        match self {
            NodeType::Node(n) => vec![n.out_dims.clone()],
            NodeType::SubGraph { out_dims, .. } => out_dims.clone(),
        }
    }

    /// Returns the scales of the node's output.
    pub fn out_scales(&self) -> Vec<crate::Scale> {
        match self {
            NodeType::Node(n) => vec![n.out_scale],
            NodeType::SubGraph { out_scales, .. } => out_scales.clone(),
        }
    }

    /// Returns a string representation of the operation.
    pub fn as_str(&self) -> String {
        match self {
            NodeType::Node(n) => n.opkind.as_string(),
            NodeType::SubGraph { .. } => "SUBGRAPH".into(),
        }
    }

    /// Returns true if the operation is a rebase
    pub fn is_rebase(&self) -> bool {
        match self {
            NodeType::Node(n) => matches!(n.opkind, SupportedOp::RebaseScale { .. }),
            NodeType::SubGraph { .. } => false,
        }
    }

    /// Returns true if the operation is an input.
    pub fn is_input(&self) -> bool {
        match self {
            NodeType::Node(n) => n.opkind.is_input(),
            NodeType::SubGraph { .. } => false,
        }
    }
    /// Returns true if the operation is a const.
    pub fn is_constant(&self) -> bool {
        match self {
            NodeType::Node(n) => n.opkind.is_constant(),
            NodeType::SubGraph { .. } => false,
        }
    }

    /// Returns the node's unique identifier.
    pub fn idx(&self) -> usize {
        match self {
            NodeType::Node(n) => n.idx,
            NodeType::SubGraph { idx, .. } => *idx,
        }
    }

    /// decrement const num times used
    pub fn decrement_use(&mut self) {
        match self {
            NodeType::Node(n) => n.num_uses -= 1,
            NodeType::SubGraph { .. } => log::warn!("Cannot decrement const of subgraph"),
        }
    }

    /// bunp scale of node
    pub fn bump_scale(&mut self, scale: crate::Scale) {
        match self {
            NodeType::Node(n) => n.out_scale = scale,
            NodeType::SubGraph { .. } => log::warn!("Cannot bump scale of subgraph"),
        }
    }

    /// Replace the operation kind of the node.
    pub fn replace_opkind(&mut self, opkind: SupportedOp) {
        match self {
            NodeType::Node(n) => n.opkind = opkind,
            NodeType::SubGraph { .. } => log::warn!("Cannot replace opkind of subgraph"),
        }
    }

    /// Returns the operation kind of the node (if any).
    pub fn opkind(&self) -> SupportedOp {
        match self {
            NodeType::Node(n) => n.opkind.clone(),
            NodeType::SubGraph { .. } => SupportedOp::Unknown(Unknown),
        }
    }

    /// check if it is a softmax
    pub fn is_softmax(&self) -> bool {
        match self {
            NodeType::Node(n) => n.is_softmax(),
            NodeType::SubGraph { .. } => false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
/// A set of EZKL nodes that represent a computational graph.
pub struct ParsedNodes {
    /// The nodes in the graph.
    pub nodes: BTreeMap<usize, NodeType>,
    inputs: Vec<usize>,
    outputs: Vec<Outlet>,
    output_types: Vec<InputType>,
}

impl ParsedNodes {
    /// Returns the output types of the computational graph.
    pub fn get_output_types(&self) -> Vec<InputType> {
        self.output_types.clone()
    }

    /// Returns the number of the computational graph's inputs
    pub fn num_inputs(&self) -> usize {
        self.inputs.len()
    }

    /// Input types
    pub fn get_input_types(&self) -> Result<Vec<InputType>, GraphError> {
        self.inputs
            .iter()
            .map(|o| {
                match self
                    .nodes
                    .get(o)
                    .ok_or(GraphError::MissingNode(*o))?
                    .opkind()
                {
                    SupportedOp::Input(Input { datum_type, .. }) => Ok(datum_type.clone()),
                    _ => Err(GraphError::InvalidInputTypes),
                }
            })
            .collect::<Result<Vec<_>, _>>()
    }

    ///  Returns shapes of the computational graph's inputs
    pub fn input_shapes(&self) -> Result<Vec<Vec<usize>>, GraphError> {
        let mut inputs = vec![];

        for input in self.inputs.iter() {
            let node = self
                .nodes
                .get(input)
                .ok_or(GraphError::MissingNode(*input))?;
            let input_dims = node.out_dims();
            let input_dim = input_dims.first().ok_or(GraphError::MissingNode(*input))?;
            inputs.push(input_dim.clone());
        }

        Ok(inputs)
    }

    /// Returns the number of the computational graph's outputs
    pub fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Returns shapes of the computational graph's outputs
    pub fn output_shapes(&self) -> Result<Vec<Vec<usize>>, GraphError> {
        let mut outputs = vec![];

        for output in self.outputs.iter() {
            let (idx, outlet) = output;
            let node = self.nodes.get(idx).ok_or(GraphError::MissingNode(*idx))?;
            let out_dims = node.out_dims();
            let out_dim = out_dims
                .get(*outlet)
                .ok_or(GraphError::MissingNode(*outlet))?;
            outputs.push(out_dim.clone());
        }

        Ok(outputs)
    }

    /// Returns the fixed point scale of the computational graph's inputs
    pub fn get_input_scales(&self) -> Vec<crate::Scale> {
        let input_nodes = self.inputs.iter();
        input_nodes
            .flat_map(|idx| {
                self.nodes
                    .get(idx)
                    .ok_or(GraphError::MissingNode(*idx))
                    .map(|n| n.out_scales())
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Returns the fixed point scale of the computational graph's outputs
    pub fn get_output_scales(&self) -> Result<Vec<crate::Scale>, GraphError> {
        let output_nodes = self.outputs.iter();
        output_nodes
            .map(|(idx, outlet)| {
                Ok(self
                    .nodes
                    .get(idx)
                    .ok_or(GraphError::MissingNode(*idx))?
                    .out_scales()[*outlet])
            })
            .collect::<Result<Vec<_>, GraphError>>()
    }
}

impl Model {
    /// Invalidates the circuit cache when model changes
    pub fn invalidate_cache(&mut self) {
        self.circuit_cache.is_valid = false;
        self.circuit_cache.clear_values();
        info!("*****Circuit cache invalidated");
    }
    
    /// Enable value reuse for combined witness+prove operations
    /// Call this after witness generation and before proving to skip redundant computation
    pub fn enable_value_reuse(&mut self) {
        self.circuit_cache.enable_value_reuse();
        info!("*****Value cache reuse enabled");
    }
    
    /// Disable value reuse and clear cached values to free memory
    pub fn disable_value_reuse(&mut self) {
        self.circuit_cache.disable_value_reuse();
        info!("*****Value cache reuse disabled");
    }

    /// Creates a `Model` from a specified path to an Onnx file.
    /// # Arguments
    /// * `reader` - A reader for an Onnx file.
    /// * `run_args` - [RunArgs]
    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    pub fn new(reader: &mut dyn std::io::Read, run_args: &RunArgs) -> Result<Self, GraphError> {
        let visibility = VarVisibility::from_args(run_args)?;

        let graph = Self::load_onnx_model(reader, run_args, &visibility)?;

        let om = Model { 
            graph, 
            visibility,
            circuit_cache: CircuitStructureCache::new(),
        };

        debug!("\n {}", om.table_nodes());

        Ok(om)
    }

    /// Gets the input types from the parsed nodes
    pub fn get_input_types(&self) -> Result<Vec<InputType>, GraphError> {
        self.graph.get_input_types()
    }

    /// Gets the output types from the parsed nodes
    pub fn get_output_types(&self) -> Vec<InputType> {
        self.graph.get_output_types()
    }

    ///
    pub fn save(&self, path: PathBuf) -> Result<(), GraphError> {
        let f = std::fs::File::create(&path).map_err(|e| {
            GraphError::ReadWriteFileError(path.display().to_string(), e.to_string())
        })?;
        let writer = std::io::BufWriter::new(f);
        bincode::serialize_into(writer, &self)?;
        Ok(())
    }

    ///
    pub fn load(path: PathBuf) -> Result<Self, GraphError> {
        // read bytes from file
        let mut f = std::fs::File::open(&path).map_err(|e| {
            GraphError::ReadWriteFileError(path.display().to_string(), e.to_string())
        })?;
        let metadata = fs::metadata(&path).map_err(|e| {
            GraphError::ReadWriteFileError(path.display().to_string(), e.to_string())
        })?;
        let mut buffer = vec![0; metadata.len() as usize];
        f.read_exact(&mut buffer).map_err(|e| {
            GraphError::ReadWriteFileError(path.display().to_string(), e.to_string())
        })?;
        let result = bincode::deserialize(&buffer)?;
        Ok(result)
    }

    /// Generate model parameters for the circuit
    pub fn gen_params(
        &mut self,
        run_args: &RunArgs,
        check_mode: CheckMode,
    ) -> Result<GraphSettings, GraphError> {
        let instance_shapes = self.instance_shapes()?;
        #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
        debug!(
            "{} {} {}",
            "model has".blue(),
            instance_shapes.len().to_string().blue(),
            "instances".blue()
        );

        let inputs: Vec<ValTensor<Fp>> = self
            .graph
            .input_shapes()?
            .iter()
            .map(|shape| {
                let len = shape.iter().product();
                let mut t: ValTensor<Fp> = (0..len)
                    .map(|_| {
                        if !self.visibility.input.is_fixed() {
                            ValType::Value(Value::<Fp>::unknown())
                        } else {
                            ValType::Constant(Fp::random(&mut rand::thread_rng()))
                        }
                    })
                    .collect::<Vec<_>>()
                    .into();

                t.reshape(shape)?;
                Ok(t)
            })
            .collect::<Result<Vec<_>, GraphError>>()?;

        let res = self.dummy_layout(
            run_args,
            &inputs,
            RegionSettings::all_false(run_args.decomp_base, run_args.decomp_legs),
        )?;

        // if we're using percentage tolerance, we need to add the necessary range check ops for it.

        Ok(GraphSettings {
            run_args: run_args.clone(),
            model_instance_shapes: instance_shapes,
            module_sizes: crate::graph::modules::ModuleSizes::default(),
            num_rows: res.num_rows,
            total_assignments: res.linear_coord,
            required_lookups: res.lookup_ops.into_iter().collect(),
            max_dynamic_input_len: res.max_dynamic_input_len,
            required_range_checks: res.range_checks.into_iter().collect(),
            model_output_scales: self.graph.get_output_scales()?,
            model_input_scales: self.graph.get_input_scales(),
            input_types: match self.get_input_types() {
                Ok(x) => Some(x),
                Err(_) => None,
            },
            output_types: Some(self.get_output_types()),
            num_dynamic_lookups: res.num_dynamic_lookups,
            total_dynamic_col_size: res.dynamic_lookup_col_coord,
            num_shuffles: res.num_shuffles,
            total_shuffle_col_size: res.shuffle_col_coord,
            total_const_size: res.total_const_size,
            check_mode,
            version: env!("CARGO_PKG_VERSION").to_string(),
            num_blinding_factors: None,
            // unix time timestamp
            #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
            timestamp: Some(
                instant::SystemTime::now()
                    .duration_since(instant::SystemTime::UNIX_EPOCH)?
                    .as_millis(),
            ),
            #[cfg(any(not(feature = "ezkl"), target_arch = "wasm32"))]
            timestamp: None,
        })
    }

    /// Runs a forward pass on sample data !
    /// # Arguments
    /// * `reader` - A reader for an Onnx file.
    /// * `model_inputs` - A vector of [Tensor]s to use as inputs to the model.
    /// * `run_args` - [RunArgs]
    pub fn forward(
        &mut self,
        model_inputs: &[Tensor<Fp>],
        run_args: &RunArgs,
        region_settings: RegionSettings,
    ) -> Result<ForwardResult, GraphError> {
        let valtensor_inputs: Vec<ValTensor<Fp>> = model_inputs
            .iter()
            .map(|x| x.map(|elem| ValType::Value(Value::known(elem))).into())
            .collect();
        let res = self.dummy_layout(run_args, &valtensor_inputs, region_settings)?;
        Ok(res.into())
    }

    /// Loads an Onnx model from a specified path.
    /// # Arguments
    /// * `reader` - A reader for an Onnx file.
    /// * `scale` - The scale to use for quantization.
    /// * `public_params` - Whether to make the params public.
    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    pub(crate) fn load_onnx_using_tract(
        reader: &mut dyn std::io::Read,
        variables: &[(String, usize)],
    ) -> Result<TractResult, GraphError> {
        use tract_onnx::tract_hir::internal::GenericFactoid;

        let mut model = tract_onnx::onnx().model_for_read(reader)?;

        let variables: std::collections::HashMap<String, usize> =
            std::collections::HashMap::from_iter(variables.iter().map(|(k, v)| (k.clone(), *v)));

        for (i, id) in model.clone().inputs.iter().enumerate() {
            let input = model.node_mut(id.node);

            if input.outputs.len() == 0 {
                return Err(GraphError::MissingOutput(id.node));
            }
            let mut fact: InferenceFact = input.outputs[0].fact.clone();

            for (i, x) in fact.clone().shape.dims().enumerate() {
                if matches!(x, GenericFactoid::Any) {
                    let batch_size = match variables.get("batch_size") {
                        Some(x) => x,
                        None => return Err(GraphError::MissingBatchSize),
                    };
                    fact.shape
                        .set_dim(i, tract_onnx::prelude::TDim::Val(*batch_size as i64));
                }
            }

            model.set_input_fact(i, fact)?;
        }

        for (i, _) in model.clone().outputs.iter().enumerate() {
            model.set_output_fact(i, InferenceFact::default())?;
        }

        let mut symbol_values = SymbolValues::default();
        for (symbol, value) in variables.iter() {
            let symbol = model.symbols.sym(symbol);
            symbol_values = symbol_values.with(&symbol, *value as i64);
            debug!("set {} to {}", symbol, value);
        }

        // Note: do not optimize the model, as the layout will depend on underlying hardware
        let typed_model = model
            .into_typed()?
            .concretize_dims(&symbol_values)?
            .into_decluttered()?;

        Ok((typed_model, symbol_values))
    }

    /// Loads an Onnx model from a specified path.
    /// # Arguments
    /// * `reader` - A reader for an Onnx file.
    /// * `scale` - The scale to use for quantization.
    /// * `public_params` - Whether to make the params public.
    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    fn load_onnx_model(
        reader: &mut dyn std::io::Read,
        run_args: &RunArgs,
        visibility: &VarVisibility,
    ) -> Result<ParsedNodes, GraphError> {
        let start_time = instant::Instant::now();

        let (model, symbol_values) = Self::load_onnx_using_tract(reader, &run_args.variables)?;

        let scales = VarScales::from_args(run_args);
        let nodes = Self::nodes_from_graph(
            &model,
            run_args,
            &scales,
            visibility,
            &symbol_values,
            None,
            None,
        )?;

        debug!("\n {}", model);

        let parsed_nodes = ParsedNodes {
            nodes,
            inputs: model.inputs.iter().map(|o| o.node).collect(),
            outputs: model.outputs.iter().map(|o| (o.node, o.slot)).collect(),
            output_types: model
                .outputs
                .iter()
                .map(|o| Ok::<InputType, GraphError>(model.outlet_fact(*o)?.datum_type.into()))
                .collect::<Result<Vec<_>, GraphError>>()?,
        };

        let duration = start_time.elapsed();
        trace!("model loading took: {:?}", duration);

        Ok(parsed_nodes)
    }

    /// Formats nodes (including subgraphs) into tables !
    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    pub fn table_nodes(&self) -> String {
        let mut node_accumulator = vec![];
        let mut string = String::new();
        for (idx, node) in &self.graph.nodes {
            match node {
                NodeType::Node(n) => {
                    node_accumulator.push(n);
                }
                NodeType::SubGraph { model, inputs, .. } => {
                    let mut table = Table::new(node_accumulator.iter());
                    table.with(tabled::settings::Style::modern());
                    table.with(tabled::settings::Shadow::new(1));
                    table.with(
                        tabled::settings::style::BorderColor::default()
                            .top(tabled::settings::Color::BG_YELLOW),
                    );
                    string = format!("{} \n\n  MAIN GRAPH \n\n{}", string, table);
                    node_accumulator = vec![];
                    string = format!(
                        "{}\n\n SUBGRAPH AT IDX {} WITH INPUTS {:?}\n{}",
                        string,
                        idx,
                        inputs,
                        model.table_nodes(),
                    );
                }
            }
        }

        let mut table = Table::new(node_accumulator.iter());
        table.with(tabled::settings::Style::modern());
        format!("{} \n{}", string, table)
    }

    /// Creates ezkl nodes from a tract graph
    /// # Arguments
    /// * `graph` - A tract graph.
    /// * `run_args` - [RunArgs]
    /// * `visibility` - Which inputs to the model are public and private (params, inputs, outputs) using [VarVisibility].
    /// * `input_scales` - The scales of the model's inputs.

    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    pub fn nodes_from_graph(
        graph: &Graph<TypedFact, Box<dyn TypedOp>>,
        run_args: &RunArgs,
        scales: &VarScales,
        visibility: &VarVisibility,
        symbol_values: &SymbolValues,
        override_input_scales: Option<Vec<crate::Scale>>,
        override_output_scales: Option<HashMap<usize, crate::Scale>>,
    ) -> Result<BTreeMap<usize, NodeType>, GraphError> {
        use crate::graph::node_output_shapes;

        let mut nodes = BTreeMap::<usize, NodeType>::new();
        let mut input_idx = 0;
        for (i, n) in graph.nodes.iter().enumerate() {
            // Extract the slope layer hyperparams
            match n.op().downcast_ref::<Scan>() {
                Some(b) => {
                    let model = b.body.clone();
                    let input_scales = n
                        .inputs
                        .iter()
                        .map(|i| {
                            Ok(nodes
                                .get(&i.node)
                                .ok_or(GraphError::MissingNode(i.node))?
                                .out_scales()[0])
                        })
                        .collect::<Result<Vec<_>, GraphError>>()?;

                    let mut input_mappings = vec![];
                    for mapping in &b.input_mapping {
                        match mapping {
                            tract_onnx::tract_hir::ops::scan::InputMapping::Scan(info) => {
                                input_mappings.push(InputMapping::Stacked {
                                    axis: info.axis,
                                    chunk: info.chunk as usize,
                                });
                            }
                            tract_onnx::tract_hir::ops::scan::InputMapping::State => {
                                input_mappings.push(InputMapping::State);
                            }
                            tract_onnx::tract_hir::ops::scan::InputMapping::Full => {
                                input_mappings.push(InputMapping::Full);
                            }
                        }
                    }

                    let input_state_idx = input_state_idx(&input_mappings);

                    let mut output_mappings = vec![];
                    for (i, mapping) in b.output_mapping.iter().enumerate() {
                        let mut mappings = vec![];
                        if let Some(outlet) = mapping.last_value_slot {
                            mappings.push(OutputMapping::Single {
                                outlet,
                                is_state: mapping.state,
                            });
                        } else if mapping.state {
                            mappings.push(OutputMapping::Single {
                                outlet: i,
                                is_state: mapping.state,
                            });
                        }
                        if let Some(last) = mapping.scan {
                            mappings.push(OutputMapping::Stacked {
                                outlet: last.0,
                                axis: last.1.axis,
                                is_state: false,
                            });
                        }

                        output_mappings.push(mappings);
                    }

                    let output_state_idx = output_state_idx(&output_mappings);

                    let mut output_scale_override = HashMap::new();
                    // if input_state_idx and output_state_idx have mismatched scales we need to rebase the scale of the output node
                    for (input_idx, output_idx) in input_state_idx.iter().zip(output_state_idx) {
                        let input_scale = input_scales[*input_idx];
                        // output mappings is a vec of vec. we need to find the outer index of the output node we want to rebase.
                        let mut traversed_len = 0;
                        for (outer_idx, mappings) in output_mappings.iter().enumerate() {
                            let mapping_len = mappings.len();
                            if traversed_len + mapping_len > output_idx {
                                let output_node_idx = b.body.outputs[outer_idx].node;
                                output_scale_override.insert(output_node_idx, input_scale);
                            }
                            traversed_len += mapping_len;
                        }
                    }

                    let subgraph_nodes = Self::nodes_from_graph(
                        &model,
                        run_args,
                        scales,
                        visibility,
                        symbol_values,
                        Some(input_scales.clone()),
                        Some(output_scale_override),
                    )?;

                    let subgraph = ParsedNodes {
                        nodes: subgraph_nodes,
                        inputs: model.inputs.iter().map(|o| o.node).collect(),
                        outputs: model.outputs.iter().map(|o| (o.node, o.slot)).collect(),
                        output_types: model
                            .outputs
                            .iter()
                            .map(|o| {
                                Ok::<InputType, GraphError>(
                                    model.outlet_fact(*o)?.datum_type.into(),
                                )
                            })
                            .collect::<Result<Vec<_>, GraphError>>()?,
                    };

                    let om = Model {
                        graph: subgraph,
                        visibility: visibility.clone(),
                        circuit_cache: CircuitStructureCache::new(),
                    };

                    let out_dims = node_output_shapes(n, symbol_values)?;

                    let mut output_scales = BTreeMap::new();

                    for (i, _mapping) in b.output_mapping.iter().enumerate() {
                        for mapping in b.output_mapping.iter() {
                            if let Some(outlet) = mapping.last_value_slot {
                                output_scales.insert(outlet, om.graph.get_output_scales()?[i]);
                            }
                            if let Some(last) = mapping.scan {
                                output_scales.insert(last.0, om.graph.get_output_scales()?[i]);
                            }
                        }
                    }

                    let out_scales = output_scales.into_values().collect_vec();

                    nodes.insert(
                        i,
                        NodeType::SubGraph {
                            model: om,
                            inputs: n.inputs.iter().map(|i| (i.node, i.slot)).collect_vec(),
                            idx: i,
                            output_mappings,
                            input_mappings,
                            out_dims,
                            out_scales,
                        },
                    );
                }
                None => {
                    let mut n =
                        Node::new(n.clone(), &mut nodes, scales, i, symbol_values, run_args)?;
                    if let Some(ref scales) = override_input_scales {
                        if let Some(inp) = n.opkind.get_input() {
                            let scale = scales[input_idx];
                            n.opkind = SupportedOp::Input(Input {
                                scale,
                                datum_type: inp.datum_type,
                                decomp: !run_args.ignore_range_check_inputs_outputs,
                            });
                            input_idx += 1;
                            n.out_scale = scale;
                        }
                    }
                    if let Some(ref scales) = override_output_scales {
                        if scales.contains_key(&i) {
                            let scale_diff = n.out_scale - scales[&i];
                            n.opkind = if scale_diff > 0 {
                                RebaseScale::rebase(n.opkind, scales[&i], n.out_scale, 1)
                            } else {
                                RebaseScale::rebase_up(n.opkind, scales[&i], n.out_scale)
                            };
                            n.out_scale = scales[&i];
                        }
                    }
                    nodes.insert(i, NodeType::Node(n));
                }
            }
        }
        Self::remove_unused_nodes(&mut nodes);

        Ok(nodes)
    }

    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    /// Removes all nodes that are consts with 0 uses
    fn remove_unused_nodes(nodes: &mut BTreeMap<usize, NodeType>) {
        // remove all nodes that are consts with 0 uses now
        nodes.retain(|_, n| match n {
            NodeType::Node(n) => match &mut n.opkind {
                SupportedOp::Constant(c) => {
                    c.empty_raw_value();
                    n.num_uses > 0
                }
                _ => n.num_uses > 0,
            },
            NodeType::SubGraph { model, .. } => {
                Self::remove_unused_nodes(&mut model.graph.nodes);
                true
            }
        });
    }

    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    /// Run tract onnx model on sample data !
    pub fn run_onnx_predictions(
        run_args: &RunArgs,
        model_path: &std::path::Path,
        data_chunks: &[GraphData],
        input_shapes: Vec<Vec<usize>>,
    ) -> Result<Vec<Vec<Tensor<f32>>>, GraphError> {
        use tract_onnx::tract_core::internal::IntoArcTensor;

        let mut file = std::fs::File::open(model_path).map_err(|e| {
            GraphError::ReadWriteFileError(model_path.display().to_string(), e.to_string())
        })?;

        let (model, _) = Model::load_onnx_using_tract(&mut file, &run_args.variables)?;

        let datum_types: Vec<DatumType> = model
            .input_outlets()?
            .iter()
            .map(|o| model.node(o.node).outputs[o.slot].fact.datum_type)
            .collect();

        let runnable_model = model.into_runnable()?;
        let mut outputs = vec![];
        for chunk in data_chunks {
            let result = runnable_model.run(chunk.to_tract_data(&input_shapes, &datum_types)?)?;
            outputs.push(
                result
                    .into_iter()
                    .map(|t| {
                        crate::graph::utilities::extract_tensor_value(t.into_arc_tensor()).unwrap()
                    })
                    .collect(),
            );
        }
        Ok(outputs)
    }

    /// Creates a `Model` from parsed run_args
    /// # Arguments
    /// * `params` - A [GraphSettings] struct holding parsed CLI arguments.
    #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
    pub fn from_run_args(run_args: &RunArgs, model: &std::path::Path) -> Result<Self, GraphError> {
        let mut file = std::fs::File::open(model).map_err(|e| {
            GraphError::ReadWriteFileError(model.display().to_string(), e.to_string())
        })?;
        Model::new(&mut file, run_args)
    }

    /// Configures a model for the circuit
    /// # Arguments
    /// * `meta` - The constraint system.
    /// * `vars` - The variables for the circuit.
    /// * `settings` - [GraphSettings]
    pub fn configure(
        meta: &mut ConstraintSystem<Fp>,
        vars: &ModelVars<Fp>,
        settings: &GraphSettings,
    ) -> Result<PolyConfig<Fp>, GraphError> {
        debug!("configuring model");

        let lookup_range = settings.run_args.lookup_range;
        let logrows = settings.run_args.logrows as usize;
        let required_lookups = settings.required_lookups.clone();
        let required_range_checks = settings.required_range_checks.clone();

        if vars.advices.len() < 3 {
            return Err(GraphError::InsufficientAdviceColumns(3));
        }

        let mut base_gate = PolyConfig::configure(
            meta,
            vars.advices[0..2].try_into()?,
            &vars.advices[2],
            settings.check_mode,
        );
        // set scale for HybridOp::RangeCheck and call self.conf_lookup on that op for percentage tolerance case
        let input = &vars.advices[0];
        let output = &vars.advices[2];
        let index = &vars.advices[1];
        for op in required_lookups {
            base_gate.configure_lookup(meta, input, output, index, lookup_range, logrows, &op)?;
        }

        for range in required_range_checks {
            base_gate.configure_range_check(meta, input, index, range, logrows)?;
        }

        if settings.requires_dynamic_lookup() {
            if vars.advices.len() < 6 {
                return Err(GraphError::InsufficientAdviceColumns(6));
            }

            base_gate.configure_dynamic_lookup(
                meta,
                vars.advices[0..3].try_into()?,
                vars.advices[3..6].try_into()?,
            )?;
        }

        if settings.requires_shuffle() {
            if vars.advices.len() < 6 {
                return Err(GraphError::InsufficientAdviceColumns(6));
            }
            base_gate.configure_shuffles(
                meta,
                vars.advices[0..3].try_into()?,
                vars.advices[3..6].try_into()?,
            )?;
        }

        Ok(base_gate)
    }

    /// Assigns values to the regions created when calling `configure`.
    /// # Arguments
    /// * `config` - [ModelConfig] holding all node configs.
    /// * `layouter` - Halo2 Layouter.
    /// * `inputs` - The values to feed into the circuit.
    /// * `vars` - The variables for the circuit.
    /// * `witnessed_outputs` - The values to compare against.
    /// * `constants` - The constants for the circuit.
    #[allow(clippy::too_many_arguments)]
    pub fn layout(
        &mut self,
        mut config: ModelConfig,
        layouter: &mut impl Layouter<Fp>,
        run_args: &RunArgs,
        inputs: &[ValTensor<Fp>],
        vars: &mut ModelVars<Fp>,
        witnessed_outputs: &[ValTensor<Fp>],
        constants: &mut ConstantsMap<Fp>,
    ) -> Result<Vec<ValTensor<Fp>>, GraphError> {
        // info!("model layout...");

        let start_time = instant::Instant::now();

        let mut results = BTreeMap::<usize, Vec<ValTensor<Fp>>>::new();

        let input_shapes = self.graph.input_shapes()?;
        for (i, input_idx) in self.graph.inputs.iter().enumerate() {
            if self.visibility.input.is_public() {
                let instance = vars
                    .instance
                    .as_ref()
                    .ok_or(GraphError::MissingInstances)?
                    .clone();
                results.insert(*input_idx, vec![instance]);
                vars.increment_instance_idx();
            } else {
                let mut input = inputs[i].clone();
                input.reshape(&input_shapes[i])?;
                results.insert(*input_idx, vec![input]);
            }
        }

        let instance_idx = vars.get_instance_idx();

        config.base.layout_tables(layouter)?;
        config.base.layout_range_checks(layouter)?;

        let original_constants = constants.clone();

        let outputs = layouter.assign_region(
            || "model",
            |region| {
                let mut thread_safe_region = RegionCtx::new_with_constants(
                    region,
                    0,
                    run_args.num_inner_cols,
                    run_args.decomp_base,
                    run_args.decomp_legs,
                    original_constants.clone(),
                );
                // we need to do this as this loop is called multiple times
                vars.set_instance_idx(instance_idx);

                let outputs = self
                    .layout_nodes(&mut config, &mut thread_safe_region, &mut results)
                    .map_err(|e| {
                        error!("{}", e);
                        halo2_proofs::plonk::Error::Synthesis
                    })?;

                if run_args.output_visibility.is_public() || run_args.output_visibility.is_fixed() {
                    let res = outputs
                        .iter()
                        .enumerate()
                        .map(|(i, output)| {
                            let comparators = if run_args.output_visibility == Visibility::Public {
                                let res = vars
                                    .instance
                                    .as_ref()
                                    .ok_or(GraphError::MissingInstances)?
                                    .clone();
                                vars.increment_instance_idx();
                                res
                            } else {
                                // if witnessed_outputs is of len less than i  error
                                if witnessed_outputs.len() <= i {
                                    return Err(GraphError::InsufficientWitnessValues);
                                }
                                witnessed_outputs[i].clone()
                            };

                            config
                                .base
                                .layout(
                                    &mut thread_safe_region,
                                    &[output.clone(), comparators],
                                    Box::new(HybridOp::Output {
                                        decomp: !run_args.ignore_range_check_inputs_outputs,
                                    }),
                                )
                                .map_err(|e| e.into())
                        })
                        .collect::<Result<Vec<_>, GraphError>>();
                    res.map_err(|e| {
                        error!("{}", e);
                        halo2_proofs::plonk::Error::Synthesis
                    })?;
                }
                // Then number of columns in the circuits
                #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
                thread_safe_region.debug_report();

                *constants = thread_safe_region.assigned_constants().clone();

                Ok(outputs)
            },
        )?;

        let duration = start_time.elapsed();
        trace!("model layout took: {:?}", duration);

        Ok(outputs)
    }

    fn layout_nodes(
        &mut self,
        config: &mut ModelConfig,
        region: &mut RegionCtx<Fp>,
        results: &mut BTreeMap<usize, Vec<ValTensor<Fp>>>,
    ) -> Result<Vec<ValTensor<Fp>>, GraphError> {
        // Track synthesis pass for cache management
        // Halo2 calls synthesize() twice: pass 0 (shape), pass 1+ (assignment)
        // We increment the counter at the END of this function, so:
        // - First call: counter=0 during processing → cache NOT used (shape pass)
        // - Second call: counter=1 during processing → cache IS used (assignment pass)
        let current_pass = self.circuit_cache.synthesis_pass_count;
        info!("***** STARTING SYNTHESIS PASS {} (layout_nodes) *****", current_pass);
        
        // index over results to get original inputs
        let orig_inputs: BTreeMap<usize, _> = results
            .clone()
            .into_iter()
            .filter(|(idx, _)| self.graph.inputs.contains(idx))
            .collect();

        // Check if we can use cached circuit structure
        let use_cache = self.circuit_cache.is_valid && !self.circuit_cache.node_order.is_empty();
        
        // If using cache, process nodes in cached order, otherwise in original order
        let node_iter: Box<dyn Iterator<Item = (usize, &NodeType)>> = if use_cache {
            // info!("using cached circuit structure");
            Box::new(self.circuit_cache.node_order.iter().map(|&idx| (idx, &self.graph.nodes[&idx])))
        } else {
            // info!("!!!not using cached circuit structure");
            Box::new(self.graph.nodes.iter().map(|(idx, node)| (*idx, node)))
        };

        // let for_start = instant::Instant::now();
        for (idx, node) in node_iter {
            let idx = idx; // Ensure idx is usize, not &usize
            // debug!("laying out {}: {}", idx, node.as_str(),);
            // Then number of columns in the circuits
            #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
            region.debug_report();
            // trace!("input indices: {:?}", node.inputs());
            // trace!("output scales: {:?}", node.out_scales());
            // trace!(
            //     "input scales: {:?}",
            //     node.inputs()
            //         .iter()
            //         .map(|(idx, outlet)| self.graph.nodes[idx].out_scales()[*outlet])
            //         .collect_vec()
            // );

            let mut values: Vec<ValTensor<Fp>> = if !node.is_input() {
                node.inputs()
                    .iter()
                    .map(|(idx, outlet)| {
                        Ok(results.get(idx).ok_or(GraphError::MissingResults)?[*outlet].clone())
                    })
                    .collect::<Result<Vec<_>, GraphError>>()?
            } else {
                // we re-assign inputs, always from the 0 outlet
                vec![results.get(&idx).ok_or(GraphError::MissingResults)?[0].clone()]
            };
            // trace!("output dims: {:?}", node.out_dims());
            // trace!(
            //     "input dims {:?}",
            //     values.iter().map(|v| v.dims()).collect_vec()
            // );

            // let start = instant::Instant::now();
            info!("###layouting node {}, can_reuse_values = {}, cached_value = {}", idx, self.circuit_cache.can_reuse_values(), self.circuit_cache.cached_values.as_ref().and_then(|cache| cache.get(&idx)).is_some());
            match &node {
                NodeType::Node(n) => {
                    let node_start = instant::Instant::now();
                    let res = if node.is_constant() && node.num_uses() == 1 {
                        info!(" --- 1 --- node {} is a constant with 1 use", n.idx);
                        let mut node = n.clone();
                        let c = node
                            .opkind
                            .get_mutable_constant()
                            .ok_or(GraphError::MissingConstants)?;
                        let const_result: Option<ValTensor<Fp>> = Some(c.quantized_values.clone().try_into()?);
                        
                        // VERIFICATION: Compare with cached value if available
                        if self.circuit_cache.can_reuse_values() {
                            if let Some(cached_tensors) = self.circuit_cache.cached_values.as_ref()
                                .and_then(|cache| cache.get(&idx)) {
                                if !cached_tensors.is_empty() && const_result.is_some() {
                                    info!("***** VERIFYING CONSTANT node {} against cache *****", idx);
                                    if let Some(ref real_val) = const_result {
                                        if let Ok(real_tensor) = real_val.get_felt_evals() {
                                            let cached_tensor = &cached_tensors[0];
                                            
                                            // Compare - use deref to access underlying slice
                                            let cached_slice: &[Fp] = cached_tensor;
                                            let real_slice: &[Fp] = &real_tensor;
                                            
                                            if cached_slice.len() == real_slice.len() {
                                                let all_match = cached_slice.iter().zip(real_slice.iter()).all(|(c, r)| c == r);
                                                if all_match {
                                                    info!("✓✓✓ CONSTANT Node {} cache MATCHES ({} elements)", idx, cached_slice.len());
                                                } else {
                                                    let mismatches = cached_slice.iter().zip(real_slice.iter()).filter(|(c, r)| c != r).count();
                                                    error!("***** CONSTANT Node {} cache MISMATCH: {}/{} values differ", idx, mismatches, cached_slice.len());
                                                }
                                            } else {
                                                error!("***** CONSTANT Node {} length mismatch: cached={}, real={}", idx, cached_slice.len(), real_slice.len());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        
                        const_result
                    } else if false {  // TEMPORARILY DISABLED - see CACHE_VERIFICATION_FAILURE_DIAGNOSIS.md
                        // TODO: Implement proper hint-based caching that calls layout() with cached hints
                        // Current issue: Skipping layout() means values aren't assigned to cells
                        // self.circuit_cache.can_reuse_values() 
                        //    && self.circuit_cache.cached_values.as_ref()
                        //        .and_then(|cache| cache.get(&idx)).is_some()
                        // This path is disabled - would skip layout() which causes verification failure
                        // See CACHE_VERIFICATION_FAILURE_DIAGNOSIS.md for details
                        log::warn!(" --- 2 (DISABLED) --- node {} cache available but not used (requires hint-based implementation)", n.idx);
                        
                        
                        // Fall through to normal path
                        config
                            .base
                            .layout(region, &values, n.opkind.clone_dyn())
                            .map_err(|e| {
                                error!("{}", e);
                                halo2_proofs::plonk::Error::Synthesis
                            })?
                    } else {
                        info!(" --- 3 --- node {} is not a constant with 1 use", n.idx);
                        // Normal path: compute (and if in real mode, also assign & constrain)
                        let normal_result = config
                            .base
                            .layout(region, &values, n.opkind.clone_dyn())
                            .map_err(|e| {
                                error!("{}", e);
                                halo2_proofs::plonk::Error::Synthesis
                            })?;
                        
                        // Verification disabled - root cause already identified
                        // See CACHE_VERIFICATION_FAILURE_DIAGNOSIS.md
                        // Issue: Cached values not assigned to cells, causing verification failure
                        
                        normal_result
                    };
                    info!("layout of {} took {:?}", idx, node_start.elapsed());


                    if let Some(mut vt) = res {
                        vt.reshape(&node.out_dims()[0])?;
                        // we get the max as for fused nodes this corresponds to the node output
                        results.insert(idx, vec![vt.clone()]);
                        //only use with mock prover
                        // debug!("------------ output node {:?}: {:?}", idx, vt.show());
                    }
                }
                NodeType::SubGraph {
                    model,
                    inputs,
                    output_mappings,
                    input_mappings,
                    ..
                } => {
                    let mut model = model.clone();
                    let original_values = values.clone();
                    let input_mappings = input_mappings.clone();

                    let input_dims = values.iter().map(|inp| inp.dims());
                    let num_iter = number_of_iterations(&input_mappings, input_dims.collect());

                    debug!(
                        "{} iteration(s) in a subgraph with inputs {:?}, sources {:?}, and outputs {:?}",
                        num_iter, inputs, model.graph.inputs, model.graph.outputs
                    );

                    let mut full_results: Vec<ValTensor<Fp>> = vec![];

                    for i in 0..num_iter {
                        // debug!(" -------------- subgraph iteration: {}", i);
                        // replace the Stacked input with the current chunk iter
                        for ((mapping, inp), og_inp) in
                            input_mappings.iter().zip(&mut values).zip(&original_values)
                        {
                            if let InputMapping::Stacked { axis, chunk } = mapping {
                                let start = i * chunk;
                                let end = (i + 1) * chunk;
                                let mut sliced_input = og_inp.clone();
                                sliced_input.slice(axis, &start, &end)?;
                                *inp = sliced_input;
                            }
                        }

                        let mut subgraph_results = BTreeMap::from_iter(
                            model
                                .graph
                                .inputs
                                .clone()
                                .into_iter()
                                .zip(values.clone().into_iter().map(|v| vec![v])),
                        );

                        let res = model.layout_nodes(config, region, &mut subgraph_results)?;

                        let mut outlets = BTreeMap::new();
                        let mut stacked_outlets = BTreeMap::new();

                        for (mappings, outlet_res) in output_mappings.iter().zip(res) {
                            for mapping in mappings {
                                match mapping {
                                    OutputMapping::Single { outlet, .. } => {
                                        outlets.insert(outlet, outlet_res.clone());
                                    }
                                    OutputMapping::Stacked { outlet, axis, .. } => {
                                        if !full_results.is_empty() {
                                            let stacked_res = full_results[*outlet]
                                                .clone()
                                                .concat_axis(outlet_res.clone(), axis)?;
                                            stacked_outlets.insert(outlet, stacked_res);
                                        }
                                        outlets.insert(outlet, outlet_res.clone());
                                    }
                                }
                            }
                        }

                        // now extend with stacked elements
                        let mut pre_stacked_outlets = outlets.clone();
                        pre_stacked_outlets.extend(stacked_outlets);

                        let outlets = outlets.into_values().collect_vec();

                        full_results = pre_stacked_outlets.into_values().collect_vec();

                        let output_states = output_state_idx(&output_mappings);
                        let input_states = input_state_idx(&input_mappings);

                        assert_eq!(
                            input_states.len(),
                            output_states.len(),
                            "input and output states must be the same length, got {:?} and {:?}",
                            input_mappings,
                            output_mappings
                        );

                        for (input_idx, output_idx) in input_states.iter().zip(output_states) {
                            assert_eq!(
                                values[*input_idx].dims(),
                                outlets[output_idx].dims(),
                                "input and output dims must be the same, got {:?} and {:?}",
                                values[*input_idx].dims(),
                                outlets[output_idx].dims()
                            );
                            values[*input_idx] = outlets[output_idx].clone();
                        }
                    }

                    //only use with mock prover
                    // trace!(
                    //     "------------ output subgraph node {:?}: {:?}",
                    //     idx,
                    //     full_results.iter().map(|x| x.show()).collect_vec()
                    // );

                    results.insert(idx, full_results);
                }
            }
            // debug!("------------ layout of {} took {:?}", idx, start.elapsed());
        }
        // info!("layout of all nodes took {:?}", for_start.elapsed());

        // we do this so we can support multiple passes of the same model and have deterministic results (Non-assigned inputs etc... etc...)
        results.extend(orig_inputs);

        // Cache circuit structure for future use if not already cached
        if !self.circuit_cache.is_valid {
            self.circuit_cache.node_order = self.graph.nodes.keys().cloned().collect();
            self.circuit_cache.is_valid = true;
            // debug!("Circuit structure cached for future optimization");
        }

        let output_nodes = self.graph.outputs.iter();
        // debug!(
        //     "model outputs are nodes: {:?}",
        //     output_nodes.clone().collect_vec()
        // );
        let outputs = output_nodes
            .map(|(idx, outlet)| {
                Ok(results.get(idx).ok_or(GraphError::MissingResults)?[*outlet].clone())
            })
            .collect::<Result<Vec<_>, GraphError>>()?;

        // Increment synthesis pass counter after processing completes
        // This ensures the NEXT call will see the incremented value
        self.circuit_cache.synthesis_pass_count += 1;
        info!("***** COMPLETED SYNTHESIS PASS {} (incremented to {}) *****", 
              current_pass, self.circuit_cache.synthesis_pass_count);

        Ok(outputs)
    }

    /// Assigns dummy values to the regions created when calling `configure`.
    /// # Arguments
    /// * `input_shapes` - The shapes of the inputs to the model.
    pub fn dummy_layout(
        &mut self,
        run_args: &RunArgs,
        inputs: &[ValTensor<Fp>],
        region_settings: RegionSettings,
    ) -> Result<DummyPassRes, GraphError> {
        debug!("calculating num of constraints using dummy model layout...");

        let start_time = instant::Instant::now();

        let mut results = BTreeMap::<usize, Vec<ValTensor<Fp>>>::new();

        for (i, input_idx) in self.graph.inputs.iter().enumerate() {
            results.insert(*input_idx, vec![inputs[i].clone()]);
        }

        let mut dummy_config =
            PolyConfig::dummy(run_args.logrows as usize, run_args.num_inner_cols);
        let mut model_config = ModelConfig {
            base: dummy_config.clone(),
            vars: ModelVars::new_dummy(),
        };

        let mut region = RegionCtx::new_dummy(0, run_args.num_inner_cols, region_settings);

        let outputs = self.layout_nodes(&mut model_config, &mut region, &mut results)?;

        if self.visibility.output.is_public() || self.visibility.output.is_fixed() {
            let res = outputs
                .iter()
                .map(|output| {
                    let mut comparator: ValTensor<Fp> = (0..output.len())
                        .map(|_| {
                            if !self.visibility.output.is_fixed() {
                                ValType::Value(Value::<Fp>::unknown())
                            } else {
                                ValType::Constant(Fp::random(&mut rand::thread_rng()))
                            }
                        })
                        .collect::<Vec<_>>()
                        .into();
                    comparator.reshape(output.dims())?;

                    dummy_config.layout(
                        &mut region,
                        &[output.clone(), comparator],
                        Box::new(HybridOp::Output {
                            decomp: !run_args.ignore_range_check_inputs_outputs,
                        }),
                    )
                })
                .collect::<Result<Vec<_>, _>>();
            res?;
        } else if !self.visibility.output.is_private() {
            for output in &outputs {
                region.update_constants(output.create_constants_map());
            }
        }

        let duration = start_time.elapsed();
        trace!("dummy model layout took: {:?}", duration);

        // Then number of columns in the circuits
        #[cfg(all(feature = "ezkl", not(target_arch = "wasm32")))]
        region.debug_report();

        // Cache computed values for potential reuse during proving
        // For each node, extract visibility from graph structure and cache values
        let mut cached_results: BTreeMap<usize, Vec<Tensor<Fp>>> = BTreeMap::new();
        let mut cached_vis: BTreeMap<usize, Vec<Visibility>> = BTreeMap::new();
        
        for (idx, val_tensors) in results.iter() {
            let mut tensors = Vec::new();
            let mut visibilities = Vec::new();
            
            // Determine visibility from the node's position in the graph
            let node_visibility = if self.graph.inputs.contains(idx) {
                self.visibility.input.clone()
            } else if self.graph.outputs.iter().any(|(out_idx, _)| out_idx == idx) {
                self.visibility.output.clone()
            } else {
                Visibility::Private  // Intermediate nodes are private
            };
            
            for (vt_idx, vt) in val_tensors.iter().enumerate() {
                if let Ok(tensor) = vt.get_felt_evals() {
                    // Reduced logging - only log on error or for first few nodes
                    if *idx < 3 {
                        debug!("💾 CACHING node {} tensor[{}]: shape={:?}, len={}, vis={:?}", 
                              idx, vt_idx, tensor.dims(), tensor.len(), node_visibility);
                    }
                    
                    tensors.push(tensor);
                    visibilities.push(node_visibility.clone());
                } else {
                    error!("❌ Could not extract felt values for node {} tensor[{}] during caching", idx, vt_idx);
                }
            }
                
            if !tensors.is_empty() {
                cached_results.insert(*idx, tensors);
                cached_vis.insert(*idx, visibilities);
            }
        }
        
        // Store in circuit cache for potential reuse
        self.circuit_cache.cached_values = Some(cached_results);
        self.circuit_cache.cached_visibility = Some(cached_vis);
        
        let num_cached = self.circuit_cache.cached_values.as_ref().unwrap().len();
        info!("*****Cached {} node values for potential reuse during proving", num_cached);
        
        // Log summary of what was cached
        info!("📊 CACHE SUMMARY after witness generation:");
        info!("  - Total nodes cached: {}", num_cached);
        if let Some(cached) = &self.circuit_cache.cached_values {
            let total_tensors: usize = cached.values().map(|v| v.len()).sum();
            let total_elements: usize = cached.values()
                .flat_map(|v| v.iter())
                .map(|t| t.len())
                .sum();
            info!("  - Total tensors: {}", total_tensors);
            info!("  - Total field elements: {}", total_elements);
        }

        let outputs = outputs
            .iter()
            .map(|x| {
                x.get_felt_evals()
                    .unwrap_or_else(|_| Tensor::new(Some(&[Fp::ZERO]), &[1]).unwrap())
            })
            .collect();

        let res = DummyPassRes {
            num_rows: region.row(),
            linear_coord: region.linear_coord(),
            max_dynamic_input_len: region.max_dynamic_input_len(),
            total_const_size: region.total_constants(),
            lookup_ops: region.used_lookups(),
            range_checks: region.used_range_checks(),
            max_lookup_inputs: region.max_lookup_inputs(),
            min_lookup_inputs: region.min_lookup_inputs(),
            max_range_size: region.max_range_size(),
            num_dynamic_lookups: region.dynamic_lookup_index(),
            dynamic_lookup_col_coord: region.dynamic_lookup_col_coord(),
            num_shuffles: region.shuffle_index(),
            shuffle_col_coord: region.shuffle_col_coord(),
            outputs,
        };

        Ok(res)
    }

    /// Retrieves all constants from the model.
    pub fn get_all_params(&self) -> Vec<Tensor<Fp>> {
        let mut params = vec![];
        for node in self.graph.nodes.values() {
            match node {
                NodeType::Node(_) => {
                    if let Some(constant) = extract_const_quantized_values(node.opkind()) {
                        params.push(constant);
                    }
                }
                NodeType::SubGraph { model, .. } => {
                    params.extend(model.get_all_params());
                }
            }
        }
        params
    }

    /// Shapes of the computational graph's constants
    pub fn const_shapes(&self) -> Vec<Vec<usize>> {
        let mut const_shapes = vec![];
        for node in self.graph.nodes.values() {
            match node {
                NodeType::Node(_) => {
                    if let Some(constant) = extract_const_quantized_values(node.opkind()) {
                        const_shapes.push(constant.dims().to_vec());
                    };
                }
                NodeType::SubGraph { model, .. } => {
                    const_shapes.extend(model.const_shapes());
                }
            }
        }
        const_shapes
    }

    /// Replaces all constants in the model with the provided values (in order of indexing), returns the number of consts
    pub fn replace_consts(&mut self, consts: &[ValTensor<Fp>]) -> usize {
        let mut const_idx = 0;
        for node in self.graph.nodes.values_mut() {
            match node {
                NodeType::Node(n) => {
                    if let SupportedOp::Constant(c) = &n.opkind {
                        let mut op = crate::circuit::Constant::new(
                            c.quantized_values.clone(),
                            c.raw_values.clone(),
                            c.decomp,
                        );
                        op.pre_assign(consts[const_idx].clone());
                        n.opkind = SupportedOp::Constant(op);

                        const_idx += 1;
                    }
                }
                NodeType::SubGraph { model, .. } => {
                    let total_consts = model.replace_consts(&consts[const_idx..]);
                    const_idx += total_consts;
                }
            }
        }
        const_idx
    }

    /// Shapes of the computational graph's public inputs (if any)
    pub fn instance_shapes(&self) -> Result<Vec<Vec<usize>>, GraphError> {
        let mut instance_shapes = vec![];
        if self.visibility.input.is_public() {
            instance_shapes.extend(self.graph.input_shapes()?);
        }
        if self.visibility.output.is_public() {
            instance_shapes.extend(self.graph.output_shapes()?);
        }
        Ok(instance_shapes)
    }

    /// Input types of the computational graph's public inputs (if any)
    pub fn instance_types(&self) -> Result<Vec<InputType>, GraphError> {
        let mut instance_types = vec![];
        if self.visibility.input.is_public() {
            instance_types.extend(self.graph.get_input_types()?);
        }
        if self.visibility.output.is_public() {
            instance_types.extend(self.graph.get_output_types());
        }
        Ok(instance_types)
    }
}
