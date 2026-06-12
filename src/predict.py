from transformers import BertTokenizer
import torch
import numpy as np
import emot

emot_obj = emot.core.emot()

def replace_emoticons(text):
    ans = emot_obj.emoticons(text)
    for i in range(len(ans['value'])):
        mean = ans['mean'][i]
        text = text.replace(ans['value'][i], mean)
    return text

def replace_emojis(text):
    ans = emot_obj.emoji(text)
    for i in range(len(ans['value'])):
        mean = ans['mean'][i]
        mean = mean.replace(':', '').replace('_', ' ')
        text = text.replace(ans['value'][i], mean)
    return text

def clean_text(sentences):
    for index, line in enumerate(sentences):
        if "\n" in line:
            sentences[index] = line.replace("\n", "")
    return sentences

def is_hate(inp):
    test_sentences = clean_text([inp])

    for i in range(len(test_sentences)):
        test_sentences[i] = replace_emoticons(test_sentences[i])
        test_sentences[i] = replace_emojis(test_sentences[i])

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    encoded_dict = tokenizer.encode_plus(
        test_sentences[0],
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    model = torch.load('model_english_task_a.pt', map_location=torch.device('cpu'))
    model.eval()

    with torch.no_grad():
        outputs = model(
            encoded_dict['input_ids'],
            attention_mask=encoded_dict['attention_mask']
        )

    pred = np.argmax(outputs.logits, axis=1).flatten()
    return bool(pred.numpy()[0])
