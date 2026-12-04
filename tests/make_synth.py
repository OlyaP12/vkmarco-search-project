# Синтетические данные в формате соревнования — только для проверки конвейера.
import os
import random
import sys

import pymorphy3

out = sys.argv[1]
n_train_q, n_test_q, n_noise = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
random.seed(0)
morph = pymorphy3.MorphAnalyzer()
base = ('дом машина город река книга школа погода цена ремонт квартира телефон работа '
        'рецепт торт фильм сериал музыка песня врач больница лечение кошка собака поезд '
        'билет москва петербург отель море пляж компьютер ноутбук программа игра футбол '
        'хоккей новость закон налог пенсия банк кредит ипотека зарплата магазин одежда '
        'обувь сад огород дерево цветок окно дверь кухня мебель стол стул краска стена').split()
forms = {w: list({f.word for f in morph.parse(w)[0].lexeme}) for w in base}
filler = ('и в на с по для как что это который также можно очень после когда только '
          'год время человек день раз сторона вопрос').split()


def text(words, n):
    out_ = []
    for _ in range(n):
        if random.random() < 0.3 and words:
            out_.append(random.choice(forms[random.choice(words)]))
        else:
            out_.append(random.choice(filler + base))
    return ' '.join(out_)


docs, qrels, objects = [], [], []
doc_id = 0
oid = 0


def new_doc(qwords, rel):
    global doc_id
    doc_id += 1
    k = max(0, min(len(qwords), rel + random.randint(-1, 1)))
    tw = random.sample(qwords, k)
    title = text(tw, random.randint(3, 10)).capitalize()
    body = text(qwords if rel > 0 else [], random.randint(50, 900)) + '. ' + text(tw, 200)
    url = f'https://{random.choice(["site", "otvet", "wiki", "shop"])}{random.randint(1, 40)}.ru/' + \
          '/'.join(random.choice(['page', 'news', 'item', 'moskva', 'dom']) for _ in range(random.randint(0, 3)))
    did = f'D{doc_id:09d}'
    docs.append((did, url, title, body))
    return did


for split, nq in (('train', n_train_q), ('test', n_test_q)):
    with open(os.path.join(out, f'vkmarco-doc{"train" if split == "train" else "eval"}-queries.tsv'), 'w') as fq:
        for q in range(nq):
            qid = q + (1 if split == 'train' else 100000)
            qwords = random.sample(base, random.randint(1, 4))
            qtext = ' '.join(random.choice(forms[w]) for w in qwords) + (' как' if random.random() < .3 else '')
            fq.write(f'{qid}\t{qtext}\n')
            for _ in range(random.randint(10, 40)):
                rel = random.choice([0, 1, 1, 1, 2, 2, 3])
                did = new_doc(qwords, rel)
                if split == 'train':
                    qrels.append(f'{qid} 0 {did} {rel}')
                else:
                    oid += 1
                    objects.append(f'{oid},{qid},{did}')
                    qrels.append(f'{qid} 0 {did} {rel}')
for _ in range(n_noise):
    new_doc([], 0)
random.shuffle(docs)
with open(os.path.join(out, 'vkmarco-docs.tsv'), 'w') as f:
    for d in docs:
        f.write('\t'.join(d) + '\n')
with open(os.path.join(out, 'vkmarco-doctrain-qrels.tsv'), 'w') as f:
    f.write('\n'.join(r for r in qrels if int(r.split()[0]) < 100000) + '\n')
with open(os.path.join(out, 'test_qrels_hidden.tsv'), 'w') as f:
    f.write('\n'.join(r for r in qrels if int(r.split()[0]) >= 100000) + '\n')
with open(os.path.join(out, 'objects.csv'), 'w') as f:
    f.write('ObjectId,QueryId,DocumentId\n' + '\n'.join(objects) + '\n')
print(len(docs), 'docs')
