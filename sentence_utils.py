import torch
from torch.utils.data import Dataset


def simple_tokenize(s: str):
    return s.lower().strip().split()


def build_vocab(sentences, min_freq=1):
    from collections import Counter

    counter = Counter()
    for s in sentences:
        counter.update(simple_tokenize(s))

    # 0: PAD, 1: SOS, 2: EOS, 3+: tokens
    itos = ["<pad>", "<sos>", "<eos>"]
    stoi = {t: i for i, t in enumerate(itos)}
    for w, c in counter.items():
        if c >= min_freq and w not in stoi:
            stoi[w] = len(stoi)
            itos.append(w)
    return stoi, itos


def encode_sentence(s, stoi, max_len=20, add_sos=False, add_eos=True):
    tokens = simple_tokenize(s)
    ids = []
    if add_sos:
        ids.append(1)
    for w in tokens:
        ids.append(stoi.get(w, 0))
    if add_eos:
        ids.append(2)
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids


class SentenceDataset(Dataset):
    def __init__(self, sentences, stoi, max_len=20, mode="ae"):
        """
        mode="ae": input = target = root sentence (reconstruction)
        mode="pair": sentences is list (src, tgt)
        """
        self.mode = mode
        self.max_len = max_len
        self.stoi = stoi
        if mode == "ae":
            self.sentences = sentences
        else:
            self.pairs = sentences

    def __len__(self):
        return len(self.sentences) if self.mode == "ae" else len(self.pairs)

    def __getitem__(self, idx):
        if self.mode == "ae":
            s = self.sentences[idx]
            x_ids = encode_sentence(s, self.stoi, self.max_len, add_sos=False, add_eos=True)
            # decoder inputs: add <sos> at beginning, remove EOS token at end
            dec_in = [1] + x_ids[:-1]
            x = torch.tensor(x_ids, dtype=torch.long)
            dec_in = torch.tensor(dec_in, dtype=torch.long)
            return x, dec_in, x  # target = x
        else:
            src, tgt = self.pairs[idx]
            src_ids = encode_sentence(src, self.stoi, self.max_len, add_sos=False, add_eos=True)
            tgt_ids = encode_sentence(tgt, self.stoi, self.max_len, add_sos=False, add_eos=True)
            tgt_in = [1] + tgt_ids[:-1]
            return (
                torch.tensor(src_ids, dtype=torch.long),
                torch.tensor(tgt_in, dtype=torch.long),
                torch.tensor(tgt_ids, dtype=torch.long),
            )