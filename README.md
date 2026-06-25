# 🎨 Generating Anime Faces with GANs

Hey! 👋 Welcome to my Season of Code (SoC) repository. 

As an aerospace undergrad who loves a good anime series, getting an AI to actually draw characters from pure static has been an incredibly fun (and sometimes frustrating!) challenge. Over the past four weeks, I’ve been building, training, and tweaking a Deep Convolutional Generative Adversarial Network (DCGAN) using PyTorch to generate original anime faces from scratch.


### 📦 The Dataset
I trained this model on the [Kaggle Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset). It contains tens of thousands of anime faces, which I preprocessed and cropped down to $64 \times 64$ pixels for the network.

---

## 🧠 My Learning Journey (Week by Week)

### Week 1: Understanding the Theory
Before writing any code, I had to understand the "minimax" game. I learned how GANs are essentially two networks fighting each other:
* **The Generator (The Forger):** Tries to draw fake anime faces from random noise.
* **The Discriminator (The Detective):** Looks at real images and the fakes, and tries to spot the difference.
I also dug into why standard linear GANs fail (hello, mode collapse) and why switching to Convolutional layers (DCGANs) is the way to go for images.

### Week 2: Writing the code 
This is where I built the actual PyTorch pipeline.
* **The Architecture:** Wrote the `ConvTranspose2d` layers to upscale noise into images, and `Conv2d` layers to downsample them for classification.
* **The Data Pipeline:** Hooked up `kagglehub` so the dataset downloads automatically, and used `torchvision.transforms` to normalize the pixel values to `[-1, 1]`.

### Weeks 3 & 4: Understanding the cGAN 
Getting a GAN to compile is easy; getting it to actually *learn* is hard.
* **Hyperparameter Tuning:** I learned the hard way that default optimizers don't work for GANs. I tweaked the learning rate to `0.0002` and dropped the Adam optimizer's Beta1 value to `0.5`. This finally stopped the Discriminator from instantly overpowering my Generator.
* **Tracking Progress:** Wrote a script to save a grid of images at the end of every epoch using a fixed noise vector, so I could watch the *exact same* faces evolve over time.

---
