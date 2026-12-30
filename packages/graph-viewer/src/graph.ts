/** Display-ready attribute preview, rather than an editable ONNX value. */
export interface GraphParameter {
  name: string;
  type: string;
  value: string;
}

/** Explicit node attribute or schema default, optionally linking child graphs. */
export interface GraphAttribute extends GraphParameter {
  /** True for a schema-supplied default, false for a stored node attribute. */
  default: boolean;
  /** Present when value is a bounded preview; request attributeValue for the complete text. */
  truncated?: true;
  graphs?: SubgraphLink[];
}

/**
 * Zero-based native node/attribute indices within the current graph scope.
 * graph is zero for a GRAPH attribute or the item index in a GRAPHS attribute.
 */
export interface SubgraphStep {
  node: number;
  attribute: number;
  graph: number;
}

/** Model-local function index, optionally tied to a call-site node. */
export interface FunctionStep {
  node?: number;
  function: number;
}

export type PipelineRole = "embedding" | "prefill" | "decode";

export interface PipelineStep {
  pipeline: PipelineRole;
}

export type GraphStep = SubgraphStep | FunctionStep | PipelineStep;

/**
 * Absolute path from the model's root graph; an empty path selects the root.
 * Steps enter a pipeline stage, graph attribute or model-local function.
 * Stage roles identify contained models; indices distinguish duplicate nodes/graphs.
 */
export type GraphPath = GraphStep[];

/** Named ancestor (including the current graph) with an absolute navigation path. */
export interface GraphBreadcrumb {
  name: string;
  path: GraphPath;
}

/** Lightweight child-graph reference; does not recursively include its nodes. */
export interface SubgraphLink extends GraphBreadcrumb {
  nodeCount: number;
}

/** Storage description; inspection does not open external weight files. */
export interface InitializerStorage {
  external: boolean;
  /** External-data location when present, otherwise null. */
  location: string | null;
}

/** Bounded, display-ready rows for a logical type or physical encoding layout. */
export interface GraphTypeDetails {
  kind: string;
  /** Parent indices precede their children; data previews never dequantize weights. */
  entries: (MetadataEntry & {
    parent?: number;
    shape?: string;
    data?: string;
  })[];
}

/** Metadata-only logical tensor size, serialized as exact decimal integers. */
export interface TensorDistribution {
  kind: "dense" | "sparse" | "encoded";
  elementCount: string | null;
  /** Dense-equivalent size; null for unknown shapes or variable-width types. */
  logicalSizeBytes: string | null;
}

/** Dense, sparse or encoded weight metadata with bounded previews. */
export interface GraphInitializer {
  name: string;
  type: string;
  shape?: string[] | null;
  /** EncodedValueProto layout description, resolving model-scoped struct references. */
  encoding?: string;
  typeDetails?: GraphTypeDetails;
  encodingDetails?: GraphTypeDetails;
  storage: InitializerStorage;
  /** Present for sparse initializers, describing their indices tensor. */
  indicesStorage?: InitializerStorage;
  distribution?: TensorDistribution;
  /** Inline values (<16 elements per dense tensor or sparse component), with exact integers. */
  value?: string;
}

/** Newest matching operator schema not newer than the model's imported opset. */
export interface OperatorSchema {
  sinceVersion: number;
  doc: string;
  defaults: GraphAttribute[];
}

/** One operator in the selected graph, with resolved schema and weight metadata. */
export interface GraphNode {
  /** Graph-local node index encoded as node-N; not the optional ONNX node name. */
  id: string;
  name: string;
  opType: string;
  /** Stored pkg.onnxscript.name_scopes, without running metadata analysis. */
  nameScopes?: string;
  /** Stored onnx_light.repeated_layer memberships, separated by |. */
  repeatedLayer?: string;
  /** Stored onnx_light.partition_group memberships, separated by |. */
  partitionGroup?: string;
  domain: string;
  inputs: string[];
  /** Implicit dependencies from nested graph attributes, excluding explicit inputs. */
  captures: string[];
  outputs: string[];
  /** Imported domain opset as text, or null when the domain has no import. */
  opset: string | null;
  attributes: GraphAttribute[];
  parameters: GraphInitializer[];
  /** Stored Constant outputs, without reading or decoding their payloads. */
  storedOutputs?: (TensorInformation & { distribution: TensorDistribution })[];
  /** Null for local function calls or when no native operator schema is available. */
  schema: OperatorSchema | null;
  /** Local function called by this node, matched by domain, name and overload. */
  function?: SubgraphLink;
  /** Summary of a contained model represented by a pipeline overview box, not an operator. */
  pipelineModel?: GraphSummary;
}

/** Tensor labels for ports and intermediate values, without tensor data. */
export interface TensorInformation {
  name: string;
  type: string | null;
  /**
   * Dimensions stay strings to preserve symbolic names. Empty for a scalar,
   * null for unknown rank, omitted for non-tensor types.
   */
  shape?: string[] | null;
}

/** Display snapshot of one graph, not a recursive serialization of the model. */
export interface Graph {
  name: string;
  /** Model IR version as exact decimal text, or null if absent or no single model applies. */
  irVersion: string | null;
  /** Declared imports, including unused domains; functions have their own imports. */
  opsets: { domain: string; version: string }[];
  /** Pipeline container or one of its stage graphs. */
  pipeline?: boolean;
  /** Persistent links to every model present in a pipeline. */
  pipelineStages?: GraphBreadcrumb[];
  /** Overrides root-only fusion availability for pipeline stage roots. */
  canFuse?: boolean;
  breadcrumbs: GraphBreadcrumb[];
  nodes: GraphNode[];
  /** Definitions listed at the model root, including functions with no call sites. */
  localFunctions: (SubgraphLink & { functionName: string })[];
  inputs: string[];
  outputs: string[];
  initializerCount: number;
  /** Initializers declared in this graph, including unused ones, excluding outer captures. */
  initializers: GraphInitializer[];
  sparseInitializers: GraphInitializer[];
  encodedInitializers: GraphInitializer[];
  tensors: TensorInformation[];
  /** SDK value classifications available before the full metadata analysis. */
  valueTags?: { name: string; tag: string }[];
  /** SDK constant analysis for graph values and graph-local node IDs. */
  constantAnalysis?: { values: string[]; nodes: string[] };
}

/** Root ports and counts without projecting individual operators, attributes or schemas. */
export type GraphSummary = Pick<
  Graph,
  | "name"
  | "inputs"
  | "outputs"
  | "initializerCount"
  | "tensors"
  | "irVersion"
  | "opsets"
> & {
  nodeCount: number;
  functionCount?: number;
  denseInitializerCount?: number;
  sparseInitializerCount?: number;
  encodedInitializerCount?: number;
  operatorTypes?: { domain: string; opType: string; count: number }[];
  statisticsAvailable?: boolean;
};

export interface MetadataEntry {
  key: string;
  value: string;
}
