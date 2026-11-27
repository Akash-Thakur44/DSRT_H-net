import {
  ModelManifestSchema,
  TrainingMetricPointSchema,
  type HnetGenerateByteEvent,
  type HnetGenerateDone,
  type HnetInspectResult,
  type ModelManifest,
  type PerturbationIntensity,
  type PerturbationKind,
  type TrainingMetricPoint,
  type WorkerRequest,
  type WorkerResponse,
} from "@/contracts/hnet";
import {
  FIXTURE_MANIFEST,
  FIXTURE_TRAINING_METRICS,
  runFixtureGenerate,
  runFixtureInspect,
} from "@/lib/fixture";

export type RuntimeMode = "onnx" | "fixture";

export function getRuntimeMode(): RuntimeMode {
  return process.env.NEXT_PUBLIC_HNET_MODE === "fixture" ? "fixture" : "onnx";
}

export class HnetClient {
  private worker: Worker | null = null;
  private mode: RuntimeMode;
  private requestCounter = 0;
  private fixtureAbort = false;
  private pendingInspect = new Map<
    string,
    { resolve: (res: HnetInspectResult) => void; reject: (err: Error) => void }
  >();
  private activeGenerate: {
    requestId: string;
    onByte: (event: HnetGenerateByteEvent) => void;
    resolve: (done: HnetGenerateDone) => void;
    reject: (err: Error) => void;
  } | null = null;
  private onProgress?: (progress: { stage: "inspect" | "generate"; file: string; progress: number }) => void;

  constructor(
    mode: RuntimeMode = getRuntimeMode(),
    onProgress?: (progress: { stage: "inspect" | "generate"; file: string; progress: number }) => void,
  ) {
    this.mode = mode;
    this.onProgress = onProgress;
  }

  private nextId(prefix: string): string {
    this.requestCounter += 1;
    return `${prefix}_${this.requestCounter}`;
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    this.worker = new Worker(new URL("../workers/hnet.worker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      if (msg.type === "LOAD_PROGRESS") {
        this.onProgress?.({ stage: msg.stage, file: msg.file, progress: msg.progress });
        return;
      }
      if (msg.type === "INSPECT_RESULT") {
        const pending = this.pendingInspect.get(msg.requestId);
        if (pending) {
          this.pendingInspect.delete(msg.requestId);
          pending.resolve(msg.result);
        }
        return;
      }
      if (msg.type === "BYTE_EVENT" && this.activeGenerate?.requestId === msg.requestId) {
        this.activeGenerate.onByte(msg.event);
        return;
      }
      if (msg.type === "DONE_EVENT" && this.activeGenerate?.requestId === msg.requestId) {
        const current = this.activeGenerate;
        this.activeGenerate = null;
        current.resolve(msg.summary);
        return;
      }
      if (msg.type === "ERROR") {
        const err = new Error(msg.message);
        if (msg.requestId && this.pendingInspect.has(msg.requestId)) {
          const pending = this.pendingInspect.get(msg.requestId)!;
          this.pendingInspect.delete(msg.requestId);
          pending.reject(err);
        }
        if (this.activeGenerate && (!msg.requestId || this.activeGenerate.requestId === msg.requestId)) {
          const current = this.activeGenerate;
          this.activeGenerate = null;
          current.reject(err);
        }
      }
    };
    this.worker.onerror = (ev) => {
      const err = new Error(ev.message || "Web Worker crashed");
      for (const [, pending] of this.pendingInspect) {
        pending.reject(err);
      }
      this.pendingInspect.clear();
      if (this.activeGenerate) {
        const current = this.activeGenerate;
        this.activeGenerate = null;
        current.reject(err);
      }
    };
    return this.worker;
  }

  async init(): Promise<{ manifest: ModelManifest; trainingMetrics: TrainingMetricPoint[] }> {
    if (this.mode === "fixture") {
      return {
        manifest: FIXTURE_MANIFEST,
        trainingMetrics: FIXTURE_TRAINING_METRICS,
      };
    }

    const [manifestRes, metricsRes] = await Promise.all([
      fetch("/models/manifest.json"),
      fetch("/models/training_metrics.json"),
    ]);
    const manifestData = manifestRes.ok
      ? ModelManifestSchema.parse(await manifestRes.json())
      : FIXTURE_MANIFEST;
    const metricsData = metricsRes.ok
      ? TrainingMetricPointSchema.array().parse(await metricsRes.json())
      : FIXTURE_TRAINING_METRICS;

    const worker = this.ensureWorker();
    const initMsg: WorkerRequest = { type: "INIT_INSPECT" };
    worker.postMessage(initMsg);

    return {
      manifest: manifestData,
      trainingMetrics: metricsData,
    };
  }

  async inspect(params: {
    text: string;
    perturbation: PerturbationKind;
    seed?: number;
    intensity?: PerturbationIntensity;
  }): Promise<HnetInspectResult> {
    if (this.mode === "fixture") {
      return runFixtureInspect(params);
    }
    const worker = this.ensureWorker();
    const requestId = this.nextId("inspect");
    return new Promise<HnetInspectResult>((resolve, reject) => {
      this.pendingInspect.set(requestId, { resolve, reject });
      const msg: WorkerRequest = {
        type: "INSPECT_REQUEST",
        requestId,
        text: params.text,
        perturbation: params.perturbation,
        seed: params.seed,
        intensity: params.intensity,
      };
      worker.postMessage(msg);
    });
  }

  async generate(params: {
    prefix: string;
    maxNewBytes: number;
    temperature: number;
    topK: number;
    onByte: (event: HnetGenerateByteEvent) => void;
  }): Promise<HnetGenerateDone> {
    if (this.mode === "fixture") {
      this.fixtureAbort = false;
      return runFixtureGenerate({
        prefix: params.prefix,
        maxNewBytes: params.maxNewBytes,
        shouldAbort: () => this.fixtureAbort,
        onByte: params.onByte,
      });
    }

    const worker = this.ensureWorker();
    const requestId = this.nextId("gen");
    return new Promise<HnetGenerateDone>((resolve, reject) => {
      this.activeGenerate = {
        requestId,
        onByte: params.onByte,
        resolve,
        reject,
      };
      const msg: WorkerRequest = {
        type: "GENERATE_REQUEST",
        requestId,
        prefix: params.prefix,
        maxNewBytes: params.maxNewBytes,
        temperature: params.temperature,
        topK: params.topK,
      };
      worker.postMessage(msg);
    });
  }

  abortGenerate(): void {
    if (this.mode === "fixture") {
      this.fixtureAbort = true;
      return;
    }
    if (this.worker) {
      const msg: WorkerRequest = { type: "ABORT_GENERATE" };
      this.worker.postMessage(msg);
    }
  }

  dispose(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  }
}
