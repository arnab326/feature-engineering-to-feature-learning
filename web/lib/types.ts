/** The fields of web/public/data/ that sections 4 to 7 read; docs/DATA_CONTRACT.md describes them. */
export type Version = "original" | "revised";

export type SentimentAccuracy = {
  model: string;
  version: Version;
  metric: string;
  n_seeds: number;
  mean: number;
  std_sample: number | null;
  baseline_majority_class: number;
  seed_intervals: { seed: number; ci95_low: number; ci95_high: number }[];
};

export type Accuracy = {
  sentiment: SentimentAccuracy[];
  ag_news: {
    metric: string;
    value: number;
    baseline_majority_class: number;
    ci95_low: number | null;
    ci95_high: number | null;
    n_documents: number;
  }[];
};

export type Rq4Word = { term: string; chi2_rank: number; attribution_rank: number };
export type TopK = { k: number; overlap: number; chance: number | null };
export type Rq4Method = { n_documents: number; spearman: number; top_k: TopK[]; words: Rq4Word[] };
export type Rq4Dataset = {
  min_documents: number;
  methods: { integrated_gradients: Rq4Method; occlusion: Rq4Method };
  chi2: { top_per_class: number; n_documents: number };
};
export type Rq4 = { datasets: { sentiment: Rq4Dataset; ag_news: Rq4Dataset } };

type Counts = Record<string, { original: { total: number }; revised?: { total: number } }>;

export type Meta = {
  datasets: { sentiment: { counts: Counts }; ag_news: { counts: Counts } };
  runs: {
    experiment: string;
    dataset: "sentiment" | "ag_news";
    base_model: string | null;
    device: string | null;
    log_committed_at: string | null;
  }[];
};
