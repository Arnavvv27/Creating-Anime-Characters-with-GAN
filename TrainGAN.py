import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import kagglehub

# 1. GENERATOR ARCHITECTURE 

class Generator(nn.Module):
    def __init__(self, latent_dim):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, input):
        return self.main(input)


# 2. DISCRIMINATOR ARCHITECTURE 

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input).view(-1)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)



# 3. PROTECTED ENTRY POINT 

if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = "output_faces"
    os.makedirs(output_dir, exist_ok=True)

    # Automatically download the anime face dataset from Kaggle
    print("Downloading dataset from Kaggle (this may take a moment)...")
    dataset_path = kagglehub.dataset_download("splcher/animefacedataset")
    print(f"Dataset securely downloaded to: {dataset_path}")

    # Hyperparameters
    batch_size = 128
    image_size = 64
    latent_dim = 100  
    num_epochs = 50   
    lr = 0.0002       

    # Transform images
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Load the dataset
    dataset = dset.ImageFolder(root=dataset_path, transform=transform)
    # num_workers=2 is now perfectly safe because it lives inside the __main__ clause
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    # Initialize models
    netG = Generator(latent_dim).to(device)
    netD = Discriminator().to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    # Setup Loss and Optimizers
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)

    print("Starting Adversarial Training Loop...")

    for epoch in range(num_epochs):
        for i, data in enumerate(dataloader, 0):
            
            real_images = data[0].to(device)
            current_batch_size = real_images.size(0)
            
            # --- Train Discriminator ---
            netD.zero_grad()
            
            labels = torch.full((current_batch_size,), 1.0, dtype=torch.float, device=device)
            output = netD(real_images)
            lossD_real = criterion(output, labels)
            lossD_real.backward()
            
            noise = torch.randn(current_batch_size, latent_dim, 1, 1, device=device)
            fake_images = netG(noise)
            labels.fill_(0.0)  
            output = netD(fake_images.detach())  
            lossD_fake = criterion(output, labels)
            lossD_fake.backward()
            
            optimizerD.step()  

            # --- Train Generator ---
            netG.zero_grad()
            labels.fill_(1.0)  
            output = netD(fake_images)  
            lossG = criterion(output, labels)
            lossG.backward()
            
            optimizerG.step()  

            if i % 50 == 0:
                print(f"[{epoch}/{num_epochs}][{i}/{len(dataloader)}] "
                      f"Loss_D: {lossD_real.item() + lossD_fake.item():.4f} "
                      f"Loss_G: {lossG.item():.4f}")
                
        # Save a grid of samples at the end of every epoch
        with torch.no_grad():
            fake_samples = netG(fixed_noise).detach().cpu()
            grid_path = os.path.join(output_dir, f"epoch_{epoch + 1}.png")
            vutils.save_image(fake_samples, grid_path, normalize=True)
            print(f"--> [Saved Image Grid]: Check '{grid_path}' to see generation quality.")

    print("Training Complete!")