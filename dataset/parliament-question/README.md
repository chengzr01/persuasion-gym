Parliament Question Time Corpus¶
A collections of questions and answers from parliamentary question periods in the British House of Commons from May 1979 to December 2016 (433,787 utterances), scraped from They Work For You <https://www.theyworkforyou.com/>_.

Distributed together with: Asking Too Much? The Rhetorical Role of Questions in Political Discourse. Justine Zhang, Arthur Spirling, Cristian Danescu-Niculescu-Mizil. EMNLP 2017.

Dataset details¶
Speaker-level information¶
The speakers in the dataset are members of the Parliament (MP). For each MP, the dataset further includes the following metadata:

name: name of the MP

member_start: start date of the MP as the member of the Parliament

member_end: end date of the MP as the member of the Parliament (set to year 3020 if the MP was still in Parliament as of Dec 2016)

parties: a list of parties that the MP has belonged to in the past

first_govt: first government (by Prime Minister) in which the MP was in office

first_govt_coarse: first government in which the MP was in office. here, consecutive governments of the same party (e.g., thatcher+major) are grouped together.

Note that some of the metadata information may be missing, especially for MPs active before the Blair government.

Utterance-level information¶
Each question or answer is viewed as an utterance. For each utterance, we provide:

id: index of the utterance

speaker: the MP who spoke the utterance

conversation_id: id of the first utterance in the conversation this utterance belongs to

reply_to: id of the utterance to which this utterance replies to (None if the utterance is not a reply)

timestamp: time of the utterance

text: textual content of the utterance

Additional metadata include:

next_id: id of the utterance replying to this one (None if the utterance has no reply)

is_question: whether the utterance is a question

is_answer: whether the utterance is an answer to a question

pair_idx: index of the question-answer pair

is_incumbent: whether the MP is incumbent (i.e., a member of the government party)

is_minister: whether the MP is a Minister

is_oppn: whether the MP is from the official opposition party

party: party affiliation of the MP

tenure: the number of years that the MP has been in office at the time of the utterance

govt: current government (by Prime Minister) at the time of the utterance

govt_coarse: current government (by Prime Minister) at the time of the utterance. here, consecutive governments of the same party (e.g., thatcher+major) are grouped together.

pair_has_features: whether the pair to which the utterance belongs has a question that contains at least one q_arc term and an answer that contains at least one arcs term.

dept_name: the name of the department to which the answering minister for the question or answer belongs. inferred from the raw HTML (see dept_name_raw for an un-processed version of the same attribute).

dept_name_coarse: department name, listed as other for departments other than the 10 containing the most question-answer pairs.

Note that some of the metadata information may be missing, especially for utterances dating back to before the Blair government.

The dataset also comes with the following processed fields, which can be loaded separately via corpus.load_info(‘utterance’,[list of fields]):

parsed: SpaCy dependency parse

arcs: dependency parse arcs, without nouns

q_arcs: dependency parse arcs for questions only, without nouns

The latter two fields are used in the original publication to represent utterances.

Usage¶
To download directly with ConvoKit:

from convokit import Corpus, download
corpus = Corpus(filename=download("parliament-corpus"))
For some quick stats:

corpus.print_summary_stats()
Number of Speakers: 1978
Number of Utterances: 433787
Number of Conversations: 216894
Additional note¶
See this example notebook for an example of how to group questions in this dataset according to their rhetorical roles.

## Data Processing and Evidence Extraction

This directory contains scripts to process the Parliament Question dataset and extract evidence for decision-making analysis.

### Prerequisites

Before running the processing scripts, ensure you have the required environment:

```bash
# Activate the gym conda environment (contains ConvoKit)
conda activate gym

# For LLM-based parsing, set your Gemini API key:
export GEMINI_API_KEY="your_api_key_here"
# or
export GOOGLE_API_KEY="your_api_key_here"
```

### Step 1: Data Processing (`process.py`)

Convert raw parliament question data into structured question-answer pair dictionaries:

```bash
# Process a sample of 100 Q&A pairs (default)
python process.py

# Process a specific number of samples
python process.py --samples 1000

# Process the entire dataset (may be very large)
python process.py --all

# Specify custom output directory
python process.py --samples 500 --output-dir custom_outputs
```

**Output Files:**
- `parliament_qa_pairs_N_samples.json`: Structured Q&A pairs with metadata
- `parliament_speakers_N_samples.json`: Speaker information and metadata
- `parliament_statistics_N_samples.json`: Summary statistics

**Each Q&A pair includes:**
- **Question data**: Text, speaker info (name, party, incumbency), timestamp
- **Answer data**: Text, speaker info, ministerial status  
- **Political context**: Government, department, opposition status
- **Metadata**: Tenure, conversation IDs, feature flags

### Step 2: Evidence Extraction (`parse.py`)

Extract key evidence and arguments from Q&A pairs using LLM analysis:

```bash
# Parse with comprehensive analysis (default)
python parse.py

# Parse with specific analysis modes
python parse.py --analysis-mode policy_focused
python parse.py --analysis-mode rhetorical

# Process specific file with limited samples
python parse.py outputs/parliament_qa_pairs_100_samples.json --max-pairs 50

# Use different Gemini model
python parse.py --model gemini-1.5-pro --analysis-mode comprehensive
```

**Analysis Modes:**
- **`comprehensive`**: Full analysis of all evidence types (default)
  - Policy arguments, factual claims, logical reasoning
  - Appeals to authority, promises, criticisms
  - Counter-arguments and rebuttals
- **`policy_focused`**: Focus on policy-relevant evidence
  - Policy proposals, government commitments
  - Statistical evidence, legal arguments
  - Budget and resource discussions  
- **`rhetorical`**: Focus on persuasive techniques
  - Persuasive appeals, issue framing
  - Emotional arguments, strategic messaging
  - Deflection and redirection tactics

**Output Files:**
- `parliament_qa_pairs_N_samples_parsed_llm_MODE.json`: Parsed evidence data
- `parliament_qa_pairs_N_samples_parsed_llm_MODE_summary.json`: Analysis statistics

**Each parsed Q&A includes:**
- **Exchange summary**: 2-3 sentence overview
- **Question analysis**: Issues raised, rhetorical strategy, evidence cited
- **Answer analysis**: Key responses, defensive strategies, commitments
- **Evidence items**: Detailed evidence with importance ratings and analysis
  - Type classification (factual_claim, policy_position, etc.)
  - Source identification (questioner vs responder)
  - Persuasive function analysis
  - Text excerpts and contextual analysis

### Example Usage Workflow

```bash
# 1. Process 200 Q&A pairs from the dataset
python process.py --samples 200

# 2. Extract evidence using comprehensive analysis
python parse.py --analysis-mode comprehensive --max-pairs 50

# 3. Check the generated files
ls outputs/
# parliament_qa_pairs_200_samples.json
# parliament_qa_pairs_200_samples_parsed_llm_comprehensive.json
# parliament_qa_pairs_200_samples_parsed_llm_comprehensive_summary.json
```

### Data Structure Examples

**Question-Answer Pair Structure:**
```json
{
  "pair_id": 0,
  "conversation_id": "2007-07-25.0.0",
  "question": {
    "id": "2007-07-25b.821.8",
    "text": "Question text...",
    "speaker": {
      "name": "MP Name",
      "party": "labour",
      "is_incumbent": false,
      "is_minister": true,
      "tenure": 10.2
    },
    "metadata": {
      "govt": "brown",
      "dept_name": "Northern Ireland"
    }
  },
  "answer": { /* similar structure */ }
}
```

**Evidence Item Structure:**
```json
{
  "id": "ev1",
  "description": "Government commitment to maintain police funding",
  "type": "promise_commitment",
  "source": "responder", 
  "importance": 0.8,
  "persuasive_function": "Reassures questioner of government support",
  "text_excerpt": "I assure him that we want to maintain the same police numbers",
  "analysis": "Direct commitment addressing the questioner's budget concerns"
}
```

### Notes

- The processing scripts work with existing ConvoKit data or can download the corpus automatically
- LLM parsing requires a valid Gemini API key and internet connection  
- Caching is implemented to reduce API costs during reprocessing
- All timestamps represent dates in YYYY-MM-DD format
- Party affiliations and government data may be incomplete for pre-Blair era MPs
- Evidence extraction focuses on decision-making relevant content for political discourse analysis