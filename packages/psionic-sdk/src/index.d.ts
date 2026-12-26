export declare const DEFAULT_BASE_URL: string;

export interface PsionicClientOptions {
  apiKey?: string;
  baseUrl?: string;
  fetch?: typeof globalThis.fetch;
  timeoutMs?: number;
}

export interface RetainInput {
  content: string;
  title?: string;
  ref?: string;
  corpus?: string;
  tags?: string[];
  metadata?: Record<string, unknown>;
}

export interface RecallInput {
  query: string;
  corpus?: string;
  limit?: number;
  max_tokens?: number;
}

export interface SearchInput {
  query?: string;
  corpus?: string;
  tag?: string;
  after?: string;
  before?: string;
  limit?: number;
}

export interface ReflectInput {
  query: string;
  corpus?: string;
  limit?: number;
  max_tokens?: number;
}

export interface StrategyInput {
  name: string;
  trigger_query: string;
  strategy_text: string;
}

export declare class PsionicError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;
  constructor(status: number, code: string, message: string, details?: Record<string, unknown>);
}

export declare class PsionicClient {
  readonly baseUrl: string;
  constructor(options?: PsionicClientOptions);
  health(): Promise<{ status: string }>;
  serverCard(): Promise<Record<string, unknown>>;
  retain(input: RetainInput): Promise<Record<string, unknown>>;
  recall(input: RecallInput): Promise<Record<string, unknown>>;
  search(input?: SearchInput): Promise<Record<string, unknown>>;
  listMemories(filters?: Omit<SearchInput, "query">): Promise<Record<string, unknown>>;
  reflect(input: ReflectInput): Promise<Record<string, unknown>>;
  forget(ref: string): Promise<{ deleted: boolean; id?: string; ref: string }>;
  saveStrategy(input: StrategyInput): Promise<Record<string, unknown>>;
  listStrategies(): Promise<{ strategies: Record<string, unknown>[] }>;
  hitStrategy(id: string): Promise<Record<string, unknown>>;
  usage(): Promise<Record<string, unknown>>;
}

export declare function createClient(options?: PsionicClientOptions): PsionicClient;
