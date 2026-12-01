import torch

words = open('data/italian_words.txt', 'r').read().splitlines()


chars = sorted(list(set(''.join(words))))
NCHARS = len(chars) + 1

N = torch.zeros((NCHARS, NCHARS), dtype=torch.int32)

stoi = {s: i+1 for i, s in enumerate(chars)}
stoi['.'] = 0


def itos(indices):
    inverse = {i: s for s, i in stoi.items()}
    if isinstance(indices, int) or (isinstance(indices, torch.Tensor)
                                    and indices.ndim == 0):
        indices = [indices]
    return ''.join(inverse[int(index)] for index in indices)


log_likelihood = 0
n = 0

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]

        N[ix1, ix2] += 1


P = (N+1).float()
P = P / P.sum(1, keepdim=True)

log_likelihood = 0.0
n = 0


for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]

        prob = P[ix1, ix2]

        log_prob = torch.log(prob)
        log_likelihood += log_prob
        n += 1


print(-log_likelihood/n)

for i in range(100):
    ix = 0
    out = []
    while True:
        p = P[ix]

        """
        queste sono le generazioni in caso di una
        distribuzione uniforme
        e quindi di un modello che non e' stato allenato
        """
        # p = torch.ones(NCHARS) / NCHARS

        ix = torch.multinomial(p, num_samples=1, replacement=True).item()
        if ix == 0:
            break
        out.append(itos(ix))

    print(''.join(out))
