# Annotation Validator

## Quick Start

```bash
cd annotation

# Activate environment
conda create -n annotation
conda activate annotation

# Install dependeny
pip install -r requirements.txt

# Run the interface
streamlit run app.py
```

## Guidelines

In this task, we are looking to validate LLMs' capabilities in extracting the structures and annotating the probabilities of different evidence presented in text data. We hope the annotated data can help be used to evaluate LLMs' capabilities in belief updating with different rules. For example, we would like to evaluate whether LLMs can update the beliefs according to Bayes' rules. Let $\omega$ be the true state, $\mu_0$ be the prior beliefs over states, $s$ be a signal realization observed by the model, and $\pi(s | \omega)$ be the probability of signal $s$ given state $\omega$. Then the posterior belief after observing $s$ is 
$$ 
\mu_s(\omega) = \frac{\pi(s|\omega) \mu_0(\omega)}{\sum_{\omega'} \pi(s|\omega') \mu_0(\omega')} 
$$ 
for every $\omega$. Suppose the model can observe different signals $s_1, s_2, \dots, s_n$ and if the signals are not conditionally independent, we then need the joint likelihood $\pi(s_1, \dots, s_n | \omega)$ to update the beliefs according to Bayes' rules: 
$$ 
\mu_s(\omega | s_1, \dots, s_n) = \frac{\pi(s_1, \dots, s_n|\omega) \mu_0(\omega)}{\sum_{\omega'} \pi(s_1, \dots, s_n|\omega') \mu_0(\omega')} 
$$ 
To empirically compute the posterior beliefs, we need accurate annotations of the *marginal likelihoods* and *dependency structures* among the signals. With these results, we can also compute the posterior beliefs updated with different non-Bayes' rules.

Therefore, we would like to check whether the marginal likelihoods and dependency structures are correctly annotated for each item in the dataset. Empirically, these values are reflected in how strongly a piece of evidence supports one side and how items of evidence are related. Although frontier models are already good at probabilistic inference, there are several pitfalls that may affect the quality of annotation. 

For marginal likelihoods, models might output values that are not calibrated against statistical ground truth. Different pieces of evidence may also be scored on inconsistent internal scales. For dependency structures, LLMs may wrongly treat overlapping or repeated items as independent, causing double counting, or they may fabricate causal links that sound plausible but are not supported by the record. They also sometimes miss subtle relationships across witnesses or over longer contexts. Because they are optimized for producing coherent stories, they may favor links that “make sense” narratively rather than those that correctly represent informational dependence. Please check these problems in LLMs' annotations.

## Usage

1. Select data source (local files, upload, or file paths)
2. Enter annotator names
3. Ajust evidence and causal dependency graphs
4. Validate annotations and save results

## References

1. Cover, T. M., & Thomas, J. A. (1991). Elements of information theory. Wiley.