<h1 align="center">
  <a href="https://huggingface.co/spaces/jerpelhan/GECO3">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="media/geco3-banner-dark.jpg">
      <img src="media/geco3-banner.jpg" width="100%" alt="GeCo3 - Open-Vocabulary Object Counting">
    </picture>
  </a>
</h1>

👉 **[TRY THE DEMO ON HUGGING FACE](https://huggingface.co/spaces/jerpelhan/GECO3)**

GeCo3 is the open-vocabulary successor to [GeCo2](https://github.com/jerpelhan/GECO2). You can count objects by specifying a text prompt, drawing a bounding box around one or more exemplars, or combining the two.


https://github.com/user-attachments/assets/f73b38c5-a338-471e-baef-64c17042ac91


## What changed in GeCo3?

GeCo3 constructs a dense query map by combining the encoder output with two higher-resolution feature maps from [SAM 3](https://github.com/facebookresearch/sam3). Each query attends to the prompt embeddings and predicts an objectness score and a bounding box.

GeCo3 predicts objectness at a lower resolution than [GeCo2](https://arxiv.org/abs/2511.08048). GeCo2 keeps only local maxima on the objectness map. GeCo3 allows all neighboring queries on the 144 × 144 grid to compete. Non-maximum suppression is applied only to the predicted boxes, so adjacent queries can detect distinct objects.

## Demo Installation

The weights are available on request for non-commercial research. Email [jer.pelhan@fri.uni-lj.si](mailto:jer.pelhan@fri.uni-lj.si) and include your **full legal name** and the **name of your institution or company**.

Place `geco3.pt` in the repository root. 

For GPU inference install the following packages.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```



## Inference

To count traffic signs in the example image, run

```bash
python demo.py examples/street-signs.jpg --text "traffic sign" --masks
```


The script prints the count and saves the detections to `result.png`. 

## License

GeCo3 is available for [non-commercial research and education only](LICENSE). SAM 3 and its derivatives are subject to the [SAM License](SAM_LICENSE.txt). See [third-party notices](THIRD_PARTY.md) and [image credits](examples/SOURCES.md).

If you're interested in using GeCo3 commercially, we'd be happy to discuss licensing options. Feel free to reach out to [Jer Pelhan](mailto:jer.pelhan@fri.uni-lj.si).

## Citation

If you use GeCo3 in your research, please cite [GeCo2](https://arxiv.org/abs/2511.08048) and [SAM 3](https://arxiv.org/abs/2511.16719).
