# Evaluation


## Retrieval using Contriever

This retrieval code is pulled from [Contriever](https://github.com/facebookresearch/contriever).

## References

[1] G. Izacard, M. Caron, L. Hosseini, S. Riedel, P. Bojanowski, A. Joulin, E. Grave [*Unsupervised Dense Information Retrieval with Contrastive Learning*](https://arxiv.org/abs/2112.09118)

```bibtex
@misc{izacard2021contriever,
      title={Unsupervised Dense Information Retrieval with Contrastive Learning}, 
      author={Gautier Izacard and Mathilde Caron and Lucas Hosseini and Sebastian Riedel and Piotr Bojanowski and Armand Joulin and Edouard Grave},
      year={2021},
      url = {https://arxiv.org/abs/2112.09118},
      doi = {10.48550/ARXIV.2112.09118},
}
```

## Gold Label
### Bio
Following the work of "Contriever" to get the reference information
```
python gold_label_for_bio.py
```
### LongFact 
```
python gold_label_for_long-fact.py
```

## Process Result
```
python process_gold_label.py
```

```
python result.py
```