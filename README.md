## Vers la création inconditionnelle de personnages avec DDIM

**GenAI Projet**

**Professeur référent :** SATOUF Arthur 

**Membres de groupe :** REN Yanhao, ZHOU Kunyao

ING 3 - Spécialité IA B

2025-2026 CY Tech

<div style="text-align: left;"> <img src="https://p.inari.site/usr/270/6a00d6e4dafdc.png" alt="batch_result.png" title="batch_result.png" width="400"/></div>

## 1. Introduction

Il s'agit d'un projet de génération inconditionnelle d'avatars d'anime utilisant le modèle DDIM.

La qualité des images générées étant variable, une sélection manuelle des meilleurs résultats a été effectuée.

![img_00032.png](https://p.inari.site/usr/270/6a00d6e51d724.png) ![img_00132.png](https://p.inari.site/usr/270/6a00d6e5a9d30.png) ![img_00196.png](https://p.inari.site/usr/270/6a00d6e6057a1.png) ![img_00183.png](https://p.inari.site/usr/270/6a00d6e65220e.png) ![img_00167.png](https://p.inari.site/usr/270/6a00d6e7520e9.png) ![img_00097.png](https://p.inari.site/usr/270/6a00d6e7c88a9.png)

## 2. Dépendances

- python : 3.12

- autre dépendances :

  ```powershell
  uv sync
  ```

## 3. Dataset

- [anime256](https://drive.google.com/file/d/1u2giUjaXvlxS8j-isMdJarj49fBnZyh5/view?usp=drive_link)

  Le dataset contient plus de 27 000 visages d'anime de haute qualité, d'une résolution de 256x256

- [anime96](https://drive.google.com/file/d/1FtXfAx3N06rzgLVQQcQd-IN6tVwiBko_/view?usp=drive_link)

  Un autre dataset comprend plus de 50 000 images d'une résolution de 96x96, de bonne qualité

Téléchargez l'archive zip, extrayez-la dans le dossier de votre choix, et modifiez la variable `DATA_DIR` dans le fichier `config.py`.

Vous pouvez télécharger n'importe lequel de ces 2 datasets pour le training. Ce projet utilise **anime256**.

## 4. Usage

Le code, à l'origine regroupé dans `main.ipynb`, a été restructuré en modules `.py`. Le fichier `main.ipynb` est conservé pour le debug et l'observation pas à pas du processus de sampling.

### Training

```powershell
python main.py --mode train
```
Temps d'entraînement par epoch (NVIDIA GeForce RTX 4080 Laptop GPU, AMP activé) :

- Sans EMA : 3 min 20 s
- Avec EMA : 3 min 40 s

[Modèle entraîné](https://drive.google.com/file/d/1EwWGH1D7w1XbsZCPyqtQHrzhfVhLz8J2/view?usp=sharing) : Téléchargez le modèle, placez-la dans le dossier `checkpoints`

#### Hyper-paramètres

```python
BATCH_SIZE = 32
HEIGHT = 64
BASE_CHANNELS = 128
EPOCH = 300
LRATE = 2e-4

WARMUP_EPOCHS = 20
WEIGHT_DECAY = 1e-4
START_FACTOR = 0.1
ETA_MIN = 2e-5
```

La configuration du taux d'apprentissage (LRATE = 2e-4) s'inspire de l'article [DDPM](https://arxiv.org/abs/2006.11239) pour les images 64x64,

>We set the learning rate to $2 \times 10^{-4}$ without any sweeping, and we lowered it to $2 \times 10^{-5}$ for the 256 × 256 images, which seemed unstable to train with the larger learning rate.

en y intégrant les optimisations suivantes :

**Planification combinée** : Un **Linear Warmup** sur les 20 premières époques pour éviter l'instabilité initiale des gradients, suivi d'une **Cosine Annealing** pour affiner la convergence en fin d'entraînement.

**Précision mixte automatique** : L'utilisation de `amp.autocast` pour les calculs en FP16 a permis d'accélérer considérablement l'entraînement et de réduire la consommation de mémoire, sans compromettre la qualité de génération.

### Génération d'images

```powershell
python main.py --mode gen
```

Par défaut, il génère 64 images ainsi qu'une grille d'images 8x8 dans le dossier `./output/images`

### Génération d'images pour le FID

```powershell
python main.py --mode gen_fid
```

Par défaut, il génère 10 000 (100 lots, 100 images/lot) images dans le dossier `./output/images_fid`

### Evaluation

```powershell
python main.py --mode eval
```

Le score **FID** est calculé à partir de 10 000 images générées, stockées dans le dossier `./output/images_fid`, et de plus de 27 000 images issues du dataset d'origine.

<img src="https://p.inari.site/usr/270/6a00d78e9d581.png" alt="image-20260510205113789.png" style="zoom:67%;" />

Analyse du score FID (86,37) et pistes d'amélioration :

- **Score modeste :** Bien que le modèle a appris efficacement les couleurs globales et la structure des visages d'anime, le résultat actuel laisse une bonne marge de progression.
- **Durée d'entraînement insuffisante :** Les 300 époques actuelles (~280k itérations) sont trop courtes. Un minimum de 550 époques est conseillé pour une meilleure convergence.
- **Capacité du modèle limitée :** La configuration `BASE_CHANNELS = 128` est légère. Un passage à 256 offrirait de bien meilleurs résultats.
- **Absence d'EMA lors de l'inférence :** Les images ont été générées sans appliquer les poids de l'EMA.

## 5. Modèle

**AnimeUNet** est une architecture de type **U-Net** utilisée pour le débruitage dans un modèle de diffusion. Le modèle prend en entrée une image bruitée $$x_t$$ et un pas de temps $$t$$. Le pas de temps est d’abord transformé par un encodage sinusoïdal puis par un MLP afin de produire une représentation temporelle globale, injectée dans chaque **ResBlock**. Le réseau suit une structure encodeur—goulot d’étranglement—décodeur : l’encodeur réduit progressivement la résolution de $$64 \times 64$$ à $$8 \times 8$$, tout en augmentant les canaux de $$C$$ à $$2C$$ ; le bloc central combine des **blocs résiduels** et de le **self-attention** ; le décodeur restaure progressivement la résolution à l’aide de convolutions transposées et concatène les caractéristiques de l’encodeur via des skip connections. Des **AttentionBlock** sont utilisés aux résolutions $$32 \times 32$$, $$16 \times 16$$ et $$8 \times 8$$ pour renforcer la modélisation globale. La sortie finale est produite par GroupNorm, SiLU et une convolution, avec la même taille spatiale que l’image d’entrée.

<img src="https://p.inari.site/usr/270/6a0080d53ec7e.png" alt="model.png" style="zoom:80%;" />

## 6. Principe

### Training

<img src="https://p.inari.site/usr/270/6a007fa4c4ce3.png" alt="image-20260510135942025-1778414383744-3.png" style="zoom:67%;" />

```python
# construct DDPM noise schedule
b_t = BETA1 + ((BETA2 - BETA1) * torch.linspace(0, 1, TIMESTEPS + 1, device=device))
a_t = 1 - b_t
ab_t = torch.cumsum(a_t.log(), dim=0).exp()
ab_t[0] = 1

def perturb_input(x, t, noise):
    return ab_t.sqrt()[t, None, None, None] * x + (1 - ab_t[t, None, None, None]).sqrt() * noise

def train(...):
    ...
    optimizer.zero_grad()
    
    # perturb data
    noise = torch.randn_like(x)
    t = torch.randint(0, TIMESTEPS, (x.shape[0],)).to(device)
    x_pert = perturb_input(x, t, noise)
    
    pred_noise = model(x_pert, t)
    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
    ...
```

### Sampling

<img src="https://p.inari.site/usr/270/6a007fc937731.png" alt="image-20260510141913982.png" style="zoom:67%;" />

```python
def denoise_ddim(x, t, t_prev, pred_noise):
    ab = ab_t[t]
    if t_prev == -1:
        ab_prev = torch.tensor(1.0, device=device)
    else:
        ab_prev = ab_t[t_prev]

    x0_pred = ab_prev.sqrt() / ab.sqrt() * (x - (1 - ab).sqrt() * pred_noise)
    dir_xt = (1 - ab_prev).sqrt() * pred_noise

    return x0_pred + dir_xt
    
eps = model(samples, t)  # predict noise e_(x_t,t)
samples = denoise_ddim(samples, i, i - step_size, eps)
```
