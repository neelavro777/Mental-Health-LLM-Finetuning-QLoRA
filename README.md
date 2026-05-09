# Large Language Model Fine-Tuning for Mental Health Counseling Utilizing QLoRA

## Abstract

This project demonstrates the fine-tuning of a lightweight Large Language Model (LLM) to generate empathetic and professional advice in response to mental health-related queries. Utilizing Quantized Low-Rank Adaptation (QLoRA), the training pipeline is optimized for memory efficiency, allowing for adaptation on consumer-grade hardware. The model was trained on a curated dataset of real-world counseling transcripts, transforming generic language generation capabilities into a domain-specific conversational agent tailored for supportive interactions.

## Problem Statement

The global demand for mental health support significantly outpaces the availability of qualified professionals. While conversational AI systems present a scalable preliminary support mechanism, general-purpose LLMs often lack the nuanced empathy, structured guidance, and professional tone required for therapeutic discourse. Fine-tuning a model specifically on clinical QA data is necessary to align the AI's responses with the established methodologies of mental health practitioners.

## Aims and Objective

* **Domain Adaptation:** To fine-tune a pre-trained causal language model to understand and respond to diverse mental health contexts (e.g., anxiety, depression, stress).
* **Resource Efficiency:** To implement a QLoRA pipeline, leveraging 4-bit quantization and parameter-efficient fine-tuning (PEFT) to minimize computational overhead.
* **Evaluative Analysis:** To assess the model's generation quality using both quantitative NLP metrics (ROUGE) and qualitative analysis of generated responses.

## Dataset Description

The dataset utilized is a curated collection of questions and answers sourced from prominent online counseling and therapy platforms.

* **Context:** Contains user inquiries spanning various mental health topics.
* **Response:** Contains corresponding answers provided by qualified and experienced psychologists.
* **Anonymization:** All data instances have been stripped of personally identifiable information (PII) to respect user privacy and adhere to ethical guidelines.

[Kaggle Dataset: Mental Health Counseling Conversations](https://www.kaggle.com/datasets/melissamonfared/mental-health-counseling-conversations-k?resource=download)

### Data Visualization

The distribution of text lengths within the dataset provides insight into the nature of the counseling interactions.

![Dataset Visualization](assets/dataset_visualization.png)

* **Distribution of Patient Input Lengths (Left):** The user queries exhibit a right-skewed distribution. The majority of patient contexts are concise, peaking heavily around the 50-word mark, indicating brief expressions of specific problems or emotions.
* **Distribution of Therapist Response Lengths (Right):** The responses provided by psychologists follow a broader and more normal distribution, peaking between 100 and 200 words. This reflects the necessity for detailed, structured, and comprehensive professional guidance in response to the user queries.

## Methodology and Workflow

The project implements a memory-efficient instruction-tuning pipeline:

1. **Model Selection:** TinyLlama-1.1B was selected as the base architecture due to its lightweight nature and fast inference capabilities.
2. **Quantization:** The base model weights were loaded in 4-bit NormalFloat (NF4) precision using the `bitsandbytes` library to drastically reduce GPU memory consumption.
3. **Low-Rank Adaptation (LoRA):** Instead of updating the entire network, small trainable rank matrices were injected into the attention modules. This preserves the pre-trained knowledge while teaching the model the specific counseling format.
4. **Data Processing:** The dataset was formatted into an instruction-response structure. Crucially, instruction tokens were masked using a `-100` label during tokenization. This forces the model to compute loss exclusively on the generated response, preventing the memorization of the prompt structure.
5. **Training:** The model was trained using the Hugging Face `Trainer` API with a paged 8-bit AdamW optimizer and a cosine learning rate scheduler.

## Results and Discussion

### Quantitative Evaluation

The model was evaluated against an unseen test set using ROUGE (Recall-Oriented Understudy for Gisting Evaluation) metrics:

* **ROUGE-1:** 0.2500
* **ROUGE-2:** 0.0318
* **ROUGE-L:** 0.1239

*Discussion:* While the quantitative scores appear low, this is standard for open-ended generative tasks. ROUGE measures exact n-gram overlap with a singular reference text. Because there are many valid, empathetic ways to respond to a mental health query, the model often generates appropriate advice that utilizes different vocabulary than the ground-truth psychologist, resulting in a low structural overlap score.

### Qualitative Evaluation

A manual test was conducted to evaluate the contextual understanding and tone of the model.

**User Prompt:**

> "I've been feeling incredibly overwhelmed at work lately and I can't seem to sleep. Everything feels like it's just piling up and I'm losing control."

**Generated Counselor Response:**

> "I think that if you want to address this issue, then you need to try some of these strategies first: 1) Find out what is causing you stress in your life.  If something has been triggering or upsetting for you, then maybe there is a way to modify that situation so that it doesn't cause as much distress. 2) Focus on the things that bring you joy and happiness.  It might be helpful to take a few minutes each day (before bedtime perhaps?) to write down three positive thoughts about yourself.  Then when you wake up in the morning, repeat those words to yourself. 3) Set realistic goals for yourself that will help you feel good about your progress"

*Discussion:* The model successfully identifies the user's stress and sleep issues. It generates a highly structured, empathetic, and actionable three-step plan. The tone is encouraging, and the advice (identifying triggers, practicing gratitude before sleep, setting realistic goals) aligns well with standard cognitive behavioral methodologies.

## Ethics Statement

This project is strictly for research and educational purposes. The fine-tuned model is an experimental AI and is **not** a substitute for professional medical advice, diagnosis, or treatment. AI models are prone to hallucination and can generate plausible but harmful or medically inaccurate statements. Any real-world deployment of such technology must incorporate rigorous safety guardrails, human-in-the-loop oversight, and clear disclaimers to the end user.

## Conclusion, Limitations, and Future Work

### Conclusion

This project successfully demonstrates the viability of utilizing QLoRA to adapt a small parameter LLM into a specialized mental health conversational agent. The resulting model exhibits the ability to generate structured, empathetic, and relevant advice.

### Limitations

* **Model Size:** The 1.1B parameter constraints limit the model's ability to maintain deep contextual memory over multi-turn conversations or grasp highly complex psychological nuances.
* **Evaluation Metric:** Standard n-gram metrics like ROUGE are insufficient for accurately measuring the quality of therapeutic dialogue.
* **Generic Responses:** Due to the nature of the training data, the model may default to generalized coping strategies rather than highly personalized interventions.
