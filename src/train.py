import time
import random
import gc
import numpy as np
import pandas as pd
import torch
import emot
from sklearn import preprocessing
from sklearn.metrics import classification_report, accuracy_score, f1_score
from torch.utils.data import TensorDataset, random_split, DataLoader, RandomSampler, SequentialSampler
from transformers import BertTokenizer, BertForSequenceClassification, AdamW, get_linear_schedule_with_warmup

SEED = 42
EPOCHS = 10
BATCH_SIZE = 8
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
MODEL_NAME = 'bert-base-uncased'

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
emot_obj = emot.core.emot()

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def replace_emoticons(text):
    ans = emot_obj.emoticons(text)
    for i in range(len(ans['value'])):
        text = text.replace(ans['value'][i], ans['mean'][i])
    return text

def replace_emojis(text):
    ans = emot_obj.emoji(text)
    for i in range(len(ans['value'])):
        mean = ans['mean'][i].replace(':', '').replace('_', ' ')
        text = text.replace(ans['value'][i], mean)
    return text

def clean_text(sentences):
    return [s.replace("\n", "") if "\n" in s else s for s in sentences]

def clean_labels(labels):
    return [l.strip() for l in labels]

def encoder_generator(tokenizer, sentences, labels):
    sent_index, input_ids, attention_masks = [], [], []
    for idx, sent in enumerate(sentences):
        sent_index.append(idx)
        encoded = tokenizer.encode_plus(
            sent, add_special_tokens=True, max_length=MAX_LENGTH,
            padding='max_length', truncation=True,
            return_attention_mask=True, return_tensors='pt'
        )
        input_ids.append(encoded['input_ids'])
        attention_masks.append(encoded['attention_mask'])
    return (torch.tensor(sent_index),
            torch.cat(input_ids, dim=0),
            torch.cat(attention_masks, dim=0),
            torch.tensor(labels))

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

df_train = pd.read_excel("hasoc_2020_en_train_new_a.xlsx", index_col=0).dropna()
df_test = pd.read_csv("english_test_1509.csv")

file_2019_1 = pd.read_csv("hasoc2019_en_test-2919.tsv", sep='\t')
file_2019_2 = pd.read_csv("english_dataset.tsv", sep="\t")

total_sentences = list(df_train['text'].values)
total_labels = list(df_train['task1'].values)
total_sentences.extend(list(file_2019_1['text'].values))
total_sentences.extend(list(file_2019_2['text'].values))
total_labels.extend(list(file_2019_1['task_1'].values))
total_labels.extend(list(file_2019_2['task_1'].values))

test_sentences = list(df_test['text'].values)
test_labels = list(df_test['task1'].values)

# Clean
total_sentences = clean_text(total_sentences)
test_sentences = clean_text(test_sentences)
total_labels = clean_labels(total_labels)
test_labels = clean_labels(test_labels)

# Emoji / emoticon replacement
for i in range(len(total_sentences)):
    total_sentences[i] = replace_emoticons(total_sentences[i])
    total_sentences[i] = replace_emojis(total_sentences[i])

for i in range(len(test_sentences)):
    test_sentences[i] = replace_emoticons(test_sentences[i])
    test_sentences[i] = replace_emojis(test_sentences[i])

# Label encode
le = preprocessing.LabelEncoder()
le.fit(total_labels)
encoded_labels = le.transform(total_labels)
encoded_test_labels = le.transform(test_labels)

# Tokenize
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
_, input_ids, attention_masks, label_tensors = encoder_generator(
    tokenizer, total_sentences, encoded_labels
)
test_sent_index, test_input_ids, test_attention_masks, test_label_tensors = encoder_generator(
    tokenizer, test_sentences, encoded_test_labels
)

print(f"Classes: {set(encoded_labels)}")
print(f"Train size: {len(total_sentences)}, Test size: {len(test_sentences)}")

# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------

dataset = TensorDataset(input_ids, attention_masks, label_tensors)
test_dataset = TensorDataset(test_sent_index, test_input_ids,
                             test_attention_masks, test_label_tensors)

train_size = int(0.75 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset),
                          batch_size=BATCH_SIZE)
val_loader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset),
                        batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, sampler=SequentialSampler(test_dataset),
                         batch_size=BATCH_SIZE)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(le.classes_),
    output_attentions=False, output_hidden_states=False
)
model.to(device)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, eps=1e-8)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=0, num_training_steps=total_steps
)

# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def categorical_accuracy(preds, y):
    max_preds = preds.argmax(dim=1, keepdim=True)
    correct = max_preds.squeeze(1).eq(y)
    return correct.sum() / torch.FloatTensor([y.shape[0]]).to(device)

def train_epoch():
    model.train()
    total_loss, total_acc = 0, 0
    for batch in train_loader:
        b_input_ids = batch[0].to(device)
        b_input_mask = batch[1].to(device)
        b_labels = batch[2].to(device)
        model.zero_grad()
        outputs = model(b_input_ids, attention_mask=b_input_mask, labels=b_labels.long())
        total_loss += outputs.loss.item()
        total_acc += categorical_accuracy(outputs.logits, b_labels).item()
        outputs.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    return total_loss / len(train_loader), total_acc / len(train_loader)

def evaluate():
    model.eval()
    total_loss, total_acc = 0, 0
    all_preds, all_true = [], []
    for batch in val_loader:
        b_input_ids = batch[0].to(device)
        b_input_mask = batch[1].to(device)
        b_labels = batch[2].to(device)
        with torch.no_grad():
            outputs = model(b_input_ids, attention_mask=b_input_mask, labels=b_labels.long())
        total_loss += outputs.loss.item()
        logits = outputs.logits.detach().cpu().numpy()
        label_ids = b_labels.to('cpu').numpy()
        preds = np.argmax(logits, axis=1).flatten()
        all_preds.extend(preds)
        all_true.extend(label_ids)
    acc = accuracy_score(all_true, all_preds)
    macro_f1 = f1_score(all_true, all_preds, average='macro')
    return total_loss / len(val_loader), acc, macro_f1, all_preds, all_true

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

best_macro_f1 = 0.0

for epoch in range(EPOCHS):
    start = time.time()
    train_loss, train_acc = train_epoch()
    val_loss, val_acc, macro_f1, _, _ = evaluate()
    elapsed = int(time.time() - start)

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        torch.save(model, 'model_english_task_a.pt')
        print(f"  -> Saved best model (Macro F1: {macro_f1:.4f})")

    print(f"Epoch {epoch+1:02} ({elapsed}s)")
    print(f"  Train Loss: {train_loss:.3f}  Acc: {train_acc*100:.2f}%")
    print(f"  Val Loss:   {val_loss:.3f}  Acc: {val_acc*100:.2f}%  Macro F1: {macro_f1:.4f}")

# ---------------------------------------------------------------------------
# Test evaluation
# ---------------------------------------------------------------------------

print("\n" + "=" * 50)
print("TEST SET EVALUATION")
print("=" * 50)

del model
gc.collect()

model = torch.load('model_english_task_a.pt', map_location=device)
model.eval()

all_test_preds, all_test_true = [], []
all_sentence_ids = []

for batch in test_loader:
    b_sent_id = batch[0].to(device)
    b_input_ids = batch[1].to(device)
    b_input_mask = batch[2].to(device)
    b_labels = batch[3].to(device)
    all_sentence_ids.extend(b_sent_id.to('cpu').numpy())
    with torch.no_grad():
        outputs = model(b_input_ids, attention_mask=b_input_mask, labels=b_labels.long())
    logits = outputs.logits.detach().cpu().numpy()
    label_ids = b_labels.to('cpu').numpy()
    preds = np.argmax(logits, axis=1).flatten()
    all_test_preds.extend(preds)
    all_test_true.extend(label_ids)

print(classification_report(all_test_true, all_test_preds,
                            target_names=le.classes_))
print(f"Accuracy: {accuracy_score(all_test_true, all_test_preds)*100:.2f}%")
print(f"Macro F1: {f1_score(all_test_true, all_test_preds, average='macro'):.4f}")
