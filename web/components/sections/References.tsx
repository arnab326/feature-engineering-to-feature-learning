import { Section } from "@/components/Section";

const REFERENCES = [
  "DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R. and Wallace, B. C. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL.",
  "Gao, L. et al. (2024). Scaling and Evaluating Sparse Autoencoders. arXiv 2406.04093.",
  "Kaushik, D., Hovy, E. and Lipton, Z. C. (2020). Learning the Difference that Makes a Difference with Counterfactually-Augmented Data. ICLR.",
  "Kaushik, D., Setlur, A., Hovy, E. and Lipton, Z. C. (2021). Explaining the Efficacy of Counterfactually Augmented Data. ICLR.",
  "Kokhlikyan, N. et al. (2020). Captum: A unified and generic model interpretability library for PyTorch. arXiv 2009.07896.",
  "Le Bail, M., Dentan, J., Buscaldi, D. and Vanier, S. (2026). Unveiling Decision-Making in LLMs for Text Classification: Extraction of influential and interpretable concepts with Sparse Autoencoders. Findings of the ACL: EACL, 2477–2504.",
  "Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. and Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. ACL.",
  "Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.",
  "Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv 1910.01108.",
  "Sundararajan, M., Taly, A. and Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.",
  "Zhang, X., Zhao, J. and LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. NeurIPS.",
];

export function References() {
  return (
    <Section id="references" summary="The work this project reproduces and builds on.">
      <ul className="flex flex-col gap-2 text-small">
        {REFERENCES.map((reference) => <li key={reference} className="wrap-anywhere">{reference}</li>)}
      </ul>
    </Section>
  );
}
