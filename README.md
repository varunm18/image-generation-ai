# Generative Image Models
Various ML Algos for Image Generation

## Details

### Algorithms Created (in net.py)
* Autoencoders
* Variational Autoencoders (VAE)
* Generative Adversarial Networks (GAN)
* Denoising Diffusion Probabilistic Models (`ddpm.ipynb`)
* Flow Matching with Classifier-Free Guidance (`flow_matching_cfg.ipynb`)


## Results

### Autoencoders (Reconstruct Input Image) 

| MNIST |
|------|
|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/b49209a8-7284-4e5a-95d1-6e04281860be"/>|

| CIFAR 10 |
|------|
|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/3a09280b-d378-4096-b1b8-d3264117ab77"/>|

### VAE (Specifically β-VAE)

| MNIST | CIFAR 10 |
|------|------|
|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/35e233b7-ed47-4f07-9671-13bdc976d2d0"/>|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/d8a077e4-8dde-42eb-8250-945a062fec38"/>|

### GAN

#### Samples

| MNIST | CIFAR 10 with DCGAN | CelebA with DCGAN |
|------|------|------|
|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/b92779b1-d5b4-416f-b4fa-0e78f7d277f6"/>|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/50767fd4-3472-455f-b2a6-6ac3d5da9a0c"/>|<img width="100%" height="100%" alt="image" src="https://github.com/user-attachments/assets/a2338241-04a9-47fd-9144-ed73d2fa20b6"/>|


#### Fixed latent vector during training

| MNIST | CIFAR 10 with DCGAN | CelebA with DCGAN |
|------|------|------|
|![MNIST GAN gif](https://github.com/varunm18/image-generation-ai/blob/main/gen_images/mnist_gan/training.gif)|![CIFAR 10 GAN gif](https://github.com/varunm18/image-generation-ai/blob/main/gen_images/cifar_gan/training.gif)|![CelebA GAN gif](https://github.com/varunm18/image-generation-ai/blob/main/gen_images/celeba_gan/training.gif)|

### DDPM

#### Info
* Cosine beta schedule
* EMA weights
* Trained in colab with Pytorch AMP

#### Samples

| MNIST | CIFAR 10 |
|------|------|
|![MNIST DDPM samples](gen_images/mnist_ddpm/timestep_0000.png)|![CIFAR 10 DDPM samples](gen_images/cifar_ddpm/timestep_0000.png)|

#### Denoising process

| MNIST | CIFAR 10 |
|------|------|
|![MNIST DDPM gif](gen_images/mnist_ddpm/samples.gif)|![CIFAR 10 DDPM gif](gen_images/cifar_ddpm/samples.gif)|

### Flow Matching (with CFG)

#### Info
* Classifier-Free Guidance (10% label dropout)
* EMA weights with warmup and PyTorch AMP

#### Samples

| MNIST | CIFAR 10 |
|------|------|
|![MNIST Flow Matching samples](gen_images/mnist_fm_cfg/step_0050.png)|![CIFAR 10 Flow Matching samples](gen_images/cifar_fm_cfg/step_0050.png)|

#### Denoising process

| MNIST | CIFAR 10 |
|------|------|
|![MNIST Flow Matching gif](gen_images/mnist_fm_cfg/samples.gif)|![CIFAR 10 Flow Matching gif](gen_images/cifar_fm_cfg/samples.gif)|

