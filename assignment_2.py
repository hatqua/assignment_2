from datasets import Dataset, DatasetDict, ClassLabel, Features, Value, Sequence
from transformers import AutoTokenizer, DataCollatorForTokenClassification, AutoModelForTokenClassification, TrainingArguments, Trainer
import numpy as np
import evaluate

ner = {'O': 0, 'B-PER': 1, 'B-LOC': 2, 'I-LOC': 3, 'I-PER': 4, 'B-ART': 5, 'I-ART': 6, 'B-MAT': 7, 'B-CON': 8, 'I-MAT': 9, 'B-SPE': 10, 'I-CON': 11, 'I-SPE': 12}
reverse_ner = {0: 'O', 1: 'B-PER', 2: 'B-LOC', 3: 'I-LOC', 4: 'I-PER', 5: 'B-ART', 6: 'I-ART', 7: 'B-MAT', 8: 'B-CON', 9: 'I-MAT', 10: 'B-SPE', 11: 'I-CON', 12: 'I-SPE'}

def fetch_elements(path_to_file):
	counter = -1
	tokens = []
	ner_tags = []
	with open(path_to_file) as file:
		for line in file:
			line = line.strip()
			if len(line) == 0:
				counter = counter + 1
				yield {"id": counter, "tokens": tokens, "ner_tags": ner_tags}
				tokens = []
				ner_tags = []
			else:
				parts = line.split(" ")
				tokens.append(parts[0])
				ner_tags.append(ner[parts[2]])
	if len(tokens) > 0:
		yield {"id": counter, "tokens": tokens, "ner_tags": ner_tags}

def align_labels_with_tokens(labels, word_ids):
	new_labels = []
	current_word = None
	for word_id in word_ids:
		if word_id != current_word:
			# Start of a new word!
			current_word = word_id
			label = -100 if word_id is None else labels[word_id]
			new_labels.append(label)
		elif word_id is None:
			# Special token
			new_labels.append(-100)
		else:
			# Same word as previous token
			label = labels[word_id]
			# If the label is B-XXX we change it to I-XXX
			if label % 2 == 1:
				label += 1
			new_labels.append(label)

	return new_labels

def tokenize_and_align_labels(examples, tokenizer):
	tokenized_inputs = tokenizer(
		examples["tokens"], truncation=True, is_split_into_words=True
	)
	all_labels = examples["ner_tags"]
	new_labels = []
	for i, labels in enumerate(all_labels):
		word_ids = tokenized_inputs.word_ids(i)
		new_labels.append(align_labels_with_tokens(labels, word_ids))

	tokenized_inputs["labels"] = new_labels
	return tokenized_inputs

def compute_metrics(eval_preds):
	logits, labels = eval_preds
	predictions = np.argmax(logits, axis=-1)

	# Remove ignored index (special tokens) and convert to labels
	true_labels = [[reverse_ner[l] for l in label if l != -100] for label in labels]
	true_predictions = [
		[reverse_ner[p] for (p, l) in zip(prediction, label) if l != -100]
		for prediction, label in zip(predictions, labels)
	]
	metric = evaluate.load("seqeval")
	all_metrics = metric.compute(predictions=true_predictions, references=true_labels)
	return {
		"precision": all_metrics["overall_precision"],
		"recall": all_metrics["overall_recall"],
		"f1": all_metrics["overall_f1"],
		"accuracy": all_metrics["overall_accuracy"],
	}

def main():
	ner_feature = Sequence(ClassLabel(len(reverse_ner), names=[reverse_ner[i] for i in range(len(reverse_ner))]))
	token_feature = Sequence(Value("string"))
	id_feature = Value("int64")
	features = Features({"id": id_feature, "tokens": token_feature, "ner_tags": ner_feature})

	train = Dataset.from_generator(fetch_elements, gen_kwargs={"path_to_file": "data/train.txt"}, features=features)
	test = Dataset.from_generator(fetch_elements, gen_kwargs={"path_to_file": "data/test.txt"}, features=features)
	val = Dataset.from_generator(fetch_elements, gen_kwargs={"path_to_file": "data/val.txt"}, features=features)

	raw_datasets = DatasetDict({"train": train, "test": test, "validation": val})
	
	model_checkpoint = "bert-base-cased"
	tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

	tokenized_datasets = raw_datasets.map(
		tokenize_and_align_labels,
		fn_kwargs={"tokenizer": tokenizer},
		batched=True,
		remove_columns=raw_datasets["train"].column_names,
	)

	data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

	model = AutoModelForTokenClassification.from_pretrained(
		model_checkpoint,
		id2label=reverse_ner,
		label2id=ner,
	)

	args = TrainingArguments(
		"bert-finetuned-ner",
		eval_strategy="epoch",
		save_strategy="epoch",
		learning_rate=2e-5,
		num_train_epochs=3,
		weight_decay=0.01,
	)

	trainer = Trainer(
		model=model,
		args=args,
		train_dataset=tokenized_datasets["train"],
		eval_dataset=tokenized_datasets["test"],
		data_collator=data_collator,
		compute_metrics=compute_metrics,
		processing_class=tokenizer,
	)
	trainer.train()

if __name__ == "__main__":
	main()