# High Level Objective

## Background

In the notebook `Advanced_Retrieval_with_LangChain_Assignment.ipynb` we have implemented the following RAG pipelines:

- Naive Retrieval (see `naive_retriever_chain`)
- Best-Matching 25 (BM25) (see `bm25_retrieval_chain`)
- Multi-Query Retrieval (see `multi_query_retrieval_chain`)
- Parent-Document Retrieval (see `parent_document_retrieval_chain`)
- Contextual Compression (see `contextual_compression_retrieval_chain`)
- Ensemble Retrieval (see `ensemble_retrieval_chain`)
- Semantic chunking (see `semantic_retrieval_chain`)

## Objective 

The objective of this exercise is to use both LangSmith and RAGAS toolchains to evaluate the performance of each RAG chain using the metrics:

- qa_evaluator (langsmith)
- helpfulness criteria evluator (langsmith)
- LLMContextRecall (ragas)
- Faithfulness (ragas)
- FactualCorrectness (ragas)
- ResponseRelevancy (ragas)
- ContextRecall (ragas)
- NoiseSensitivity (ragas)

You are to build this in the notebook `Advanced_Retrieval_with_LangChain_Assignment.ipynb` after the cell labelled "Activity #1 Code". Create subheadings for each of the key tasks and any subtasks that are needed to explain the steps involved 

# Key Tasks

## Building the Golden Data Set

To build the golden data set, please review the notebook `Synthetic_Data_Generation_RAGAS_&_Langsmith_Assignment.ipynb` especially at the section "Abstracted SDG". However the `documents` to be used to generate the golden data set is from `complaints.csv` and is already in the list `loan_compliant_data` in `Advanced_Retrieval_with_LangChain_Assignment.ipynb`. Use the same LLM used in `Synthetic_Data_Generation_RAGAS_&_Langsmith_Assignment.ipynb` for the task. 

Next make sure to convert the data set to pandas and display it in the notebook. 

Next add that data set to LangSmith by following the example of the cells in the section "Task 4: LangSmith Dataset" in `Synthetic_Data_Generation_RAGAS_&_Langsmith_Assignment.ipynb`

## Creating the evaluators

1. Reference `Synthetic_Data_Generation_RAGAS_&_Langsmith_Assignment.ipynb` for creating the LangSmith evaluators `qa_evaluator` and `helpfulness` evaluator
2. Reference `Evaluating_RAG_with_Ragas_(2025)_AI_Makerspace.ipynb` for how to use `LLMContextRecall`, `Faithfulness`, `FactualCorrectness`, `ResponseRelevancy`, `ContextRecall`, `NoiseSensitivity`, perform research on how to have these metrics incorporated into the LangSmith experiment metrics and set that up. 

## Evaluation Sanity Checkpoint

Using the golden data set and the evaluators, write the code to perform the evaluation for `naive_retriever_chain` and extract the overall metrics including average Cost (in terms of tokens and dollar cost - you can get this from Langsmith API) and average Latency (also from Langsmith API).

Pause the code generation until I have reviewed the evaluation for `naive_retriever_chain`

## Full Evaluation

Use the code in the section Evaluation Sanity Checkpoint ie. for `naive_retriever_chain` as reference to write the code for:

- Best-Matching 25 (BM25) (see `bm25_retrieval_chain`)
- Multi-Query Retrieval (see `multi_query_retrieval_chain`)
- Parent-Document Retrieval (see `parent_document_retrieval_chain`)
- Contextual Compression (see `contextual_compression_retrieval_chain`)
- Ensemble Retrieval (see `ensemble_retrieval_chain`)
- Semantic chunking (see `semantic_retrieval_chain`)

Make sure to have a section in the notebook for each

Create a comparison table with all the performance metrics eg. LLMContextRecall including the Cost and Latency data as well