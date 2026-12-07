"""Stage 2 helpers: daily-curve features, a VAE, a conditional WGAN-GP and the metrics used to judge them.

The notebook notebooks/02_generative.ipynb explains every choice made here.
"""
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist, pdist
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn

from hidden_districts import data as d

SEED = 42
N_HOURS = 24
MIN_DAILY_TRIPS = 20          # fewer than 20 pickups in a day (< 1 per hour) is too little to have a shape
DAY_TYPES = ["weekday", "weekend", "holiday", "snow"]      # the four conditions of the GAN, in this order
RARE_TYPES = ["holiday", "snow"]
SHARE_COLUMNS = [f"s_{h:02d}" for h in range(N_HOURS)]
FEATURE_COLUMNS = SHARE_COLUMNS + ["volume_index"]          # 24 hour shares + 1 volume number = 25 features
LATENT_DIM = 8                # size of the VAE latent space
VAE_EPOCHS = 80              # the validation loss has flattened by then (see the notebook)
GAN_STEPS = 6000              # generator updates; the critic is updated N_CRITIC times per generator update
N_CRITIC = 5
NOISE_DIM = 16                # size of the random input of the generator


# ---------------------------------------------------------------- data

def label_day_types(curves: pd.DataFrame) -> pd.Series:
    """One day type per row. A holiday beats snow, snow beats weekend (no holiday had >= 1 cm of snow)."""
    day_type = np.select([curves["holiday"] == 1, curves["snow_day"] == 1, curves["weekend"] == 1],
                         ["holiday", "snow", "weekend"], default="weekday")
    return pd.Series(day_type, index=curves.index, name="day_type")


def split_dates(stratum_per_date: pd.Series, test_size: float = 0.2, val_size: float = 0.1,
                seed: int = SEED) -> pd.Series:
    """Give every DATE one split: 'train', 'val' or 'test', stratified by a label per date (e.g. the day type).

    All zones of one date land in the same split, so the same day never appears in train and test.
    """
    dates = stratum_per_date.index
    train_val, test = train_test_split(dates, test_size=test_size, stratify=stratum_per_date, random_state=seed)
    val_share_of_rest = val_size / (1 - test_size)          # 10% of all dates = 12.5% of the remaining 80%
    train, val = train_test_split(train_val, test_size=val_share_of_rest,
                                  stratify=stratum_per_date[train_val], random_state=seed)
    split = pd.Series("", index=dates, name="split")
    split[train] = "train"
    split[val] = "val"
    split[test] = "test"
    return split


def add_shape_and_volume(curves: pd.DataFrame) -> pd.DataFrame:
    """Add the 25 model features to a table that already has a 'split' column.

    s_00..s_23: share of the day's pickups in each hour (sums to 1) = the SHAPE of the day.
    volume_index: log(day total / the zone's median day total on training dates) = how busy the day was for
    that zone (0 = a normal day, -0.69 = half the usual trips). Medians use training dates only (no leakage).
    """
    total = curves[d.HOUR_COLUMNS].sum(axis=1)
    shares = curves[d.HOUR_COLUMNS].div(total, axis=0).to_numpy()
    usual_total = total[curves["split"] == "train"].groupby(curves["zone_id"]).median()
    volume_index = np.log(total / curves["zone_id"].map(usual_total))
    features = pd.DataFrame(shares, columns=SHARE_COLUMNS, index=curves.index).assign(volume_index=volume_index)
    return pd.concat([curves.assign(total=total), features], axis=1)


def to_curves(scaled: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Scaled features (n x 25) -> hour shares in % (n x 24), e.g. to plot a decoded or generated day."""
    shares = scaler.inverse_transform(scaled)[:, :N_HOURS]
    return 100 * shares


# ---------------------------------------------------------------- the shared output layer

def output_to_features(raw: torch.Tensor, share_mean: torch.Tensor, share_std: torch.Tensor) -> torch.Tensor:
    """Turn 25 raw network outputs into 25 scaled features.

    The first 24 go through a softmax, so they are positive and sum to 1 like a real day; then they are scaled
    with the training mean and std, exactly like the real data. The 25th (volume index) is used as it is.
    """
    shares = torch.softmax(raw[:, :N_HOURS], dim=1)
    scaled_shares = (shares - share_mean) / share_std
    return torch.cat([scaled_shares, raw[:, N_HOURS:]], dim=1)


def as_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)


# ---------------------------------------------------------------- VAE

class VAE(nn.Module):
    """A small variational autoencoder: 25 features -> latent (mean, log-variance) -> 25 features."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, latent_dim: int = LATENT_DIM, hidden: int = 64):
        super().__init__()
        n_features = len(mean)
        self.encoder = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.to_mu = nn.Linear(hidden, latent_dim)
        self.to_logvar = nn.Linear(hidden, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, n_features))
        # buffers = fixed numbers stored with the model (not trained): mean and std of the 24 hour shares
        self.register_buffer("share_mean", as_tensor(mean[:N_HOURS]))
        self.register_buffer("share_std", as_tensor(std[:N_HOURS]))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        return self.to_mu(hidden), self.to_logvar(hidden)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return output_to_features(self.decoder(z), self.share_mean, self.share_std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)     # reparameterisation trick
        return self.decode(z), mu, logvar


def vae_loss(x: torch.Tensor, reconstruction: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
             beta: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """beta-VAE loss = reconstruction error + beta * KL. Both are summed over features / latent dims,
    then averaged over the batch."""
    reconstruction_error = ((x - reconstruction) ** 2).sum(dim=1).mean()
    kl = (-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar))).sum(dim=1).mean()
    return reconstruction_error + beta * kl, reconstruction_error, kl


def train_vae(x_train: np.ndarray, x_val: np.ndarray, mean: np.ndarray, std: np.ndarray, beta: float = 1.0,
              seed: int = SEED, latent_dim: int = LATENT_DIM, epochs: int = VAE_EPOCHS, batch_size: int = 256,
              lr: float = 1e-3) -> tuple[VAE, pd.DataFrame]:
    """Train a VAE with Adam; returns the model and the training / validation loss after every epoch."""
    torch.manual_seed(seed)
    model = VAE(mean, std, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x, x_val = as_tensor(x_train), as_tensor(x_val)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x))                      # a new random order of the days every epoch
        train_loss = 0.0
        for start in range(0, len(x), batch_size):
            batch = x[order[start:start + batch_size]]
            loss, _, _ = vae_loss(batch, *model(batch), beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val_loss = vae_loss(x_val, *model(x_val), beta)[0].item()
        history.append({"epoch": epoch + 1, "train_loss": train_loss / len(x), "val_loss": val_loss})
    return model, pd.DataFrame(history)


@torch.no_grad()
def vae_scores(model: VAE, x: np.ndarray, active_threshold: float = 0.01) -> dict:
    """Reconstruction error, KL and number of active latent dimensions on a data set.

    Reconstruction uses the latent mean (no sampling), so the score is deterministic.
    A latent dimension is 'active' if its mean changes across days: variance of mu above 0.01 (Burda et al., 2016).
    """
    x = as_tensor(x)
    mu, logvar = model.encode(x)
    reconstruction = model.decode(mu)
    kl_per_dim = (-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar))).mean(dim=0)
    return {"recon_mse": ((x - reconstruction) ** 2).mean().item(),       # per feature, in scaled units
            "kl": kl_per_dim.sum().item(),                                # nats per day
            "active_dims": int((mu.var(dim=0) > active_threshold).sum())}


@torch.no_grad()
def latent_means(model: VAE, x: np.ndarray) -> np.ndarray:
    return model.encode(as_tensor(x))[0].numpy()


@torch.no_grad()
def decode(model: VAE, z: np.ndarray) -> np.ndarray:
    return model.decode(as_tensor(z)).numpy()


@torch.no_grad()
def sample_vae(model: VAE, n: int, seed: int) -> np.ndarray:
    """n new days from the VAE: draw z from the prior N(0, I) and decode it."""
    torch.manual_seed(seed)
    return model.decode(torch.randn(n, model.to_mu.out_features)).numpy()


# ---------------------------------------------------------------- conditional WGAN-GP

class Generator(nn.Module):
    """Noise + one-hot day type -> 25 scaled features (the hour shares come out of a softmax)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, noise_dim: int = NOISE_DIM, hidden: int = 128):
        super().__init__()
        self.noise_dim = noise_dim
        self.net = nn.Sequential(nn.Linear(noise_dim + len(DAY_TYPES), hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, len(mean)))
        self.register_buffer("share_mean", as_tensor(mean[:N_HOURS]))
        self.register_buffer("share_std", as_tensor(std[:N_HOURS]))

    def forward(self, noise: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        raw = self.net(torch.cat([noise, condition], dim=1))
        return output_to_features(raw, self.share_mean, self.share_std)


class Critic(nn.Module):
    """25 features + one-hot day type -> one score (higher = looks more real). No sigmoid: this is a WGAN."""

    def __init__(self, n_features: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features + len(DAY_TYPES), hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, condition], dim=1))


def one_hot(day_type_index: np.ndarray) -> torch.Tensor:
    return nn.functional.one_hot(torch.as_tensor(day_type_index), len(DAY_TYPES)).float()


def gradient_penalty(critic: Critic, real: torch.Tensor, fake: torch.Tensor,
                     condition: torch.Tensor) -> torch.Tensor:
    """WGAN-GP: push the critic's gradient norm towards 1 on points between real and fake samples."""
    alpha = torch.rand(len(real), 1)
    mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    gradients = torch.autograd.grad(critic(mixed, condition).sum(), mixed, create_graph=True)[0]
    return ((gradients.norm(dim=1) - 1) ** 2).mean()


def train_wgan(x_train: np.ndarray, day_type_index: np.ndarray, mean: np.ndarray, std: np.ndarray,
               seed: int = SEED, steps: int = GAN_STEPS, batch_size: int = 256, n_critic: int = N_CRITIC,
               gp_weight: float = 10.0, lr: float = 1e-4, log_every: int = 100) -> tuple[Generator, pd.DataFrame]:
    """Train a conditional WGAN-GP; returns the generator and a table of the losses during training.

    Every batch draws the four day types equally often (balanced sampling), otherwise the 13 rare training
    dates would be almost never seen.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator, critic = Generator(mean, std), Critic(len(mean))
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.5, 0.9))
    x = as_tensor(x_train)
    type_counts = np.bincount(day_type_index, minlength=len(DAY_TYPES))
    weights = 1.0 / type_counts[day_type_index]
    weights = weights / weights.sum()                         # each day type gets 1/4 of the probability
    history = []
    for step in range(steps):
        for _ in range(n_critic):
            idx = rng.choice(len(x), size=batch_size, p=weights)
            real, condition = x[idx], one_hot(day_type_index[idx])
            fake = generator(torch.randn(batch_size, generator.noise_dim), condition).detach()
            wasserstein = critic(real, condition).mean() - critic(fake, condition).mean()
            critic_loss = -wasserstein + gp_weight * gradient_penalty(critic, real, fake, condition)
            opt_c.zero_grad()
            critic_loss.backward()
            opt_c.step()
        condition = one_hot(day_type_index[rng.choice(len(x), size=batch_size, p=weights)])
        generator_loss = -critic(generator(torch.randn(batch_size, generator.noise_dim), condition), condition).mean()
        opt_g.zero_grad()
        generator_loss.backward()
        opt_g.step()
        if step % log_every == 0 or step == steps - 1:
            history.append({"step": step, "wasserstein_estimate": wasserstein.item(),
                            "generator_loss": generator_loss.item()})
    return generator.eval(), pd.DataFrame(history)


@torch.no_grad()
def generate(generator: Generator, day_type: str, n: int, seed: int) -> np.ndarray:
    """n synthetic days of one day type, as scaled features (n x 25)."""
    torch.manual_seed(seed)
    condition = one_hot(np.full(n, DAY_TYPES.index(day_type)))
    return generator(torch.randn(n, generator.noise_dim), condition).numpy()


# ---------------------------------------------------------------- metrics

def median_distance(x: np.ndarray, max_rows: int = 1000, seed: int = SEED) -> float:
    """Median Euclidean distance between rows (on at most 1000 rows) = the RBF kernel bandwidth we use."""
    rng = np.random.default_rng(seed)
    rows = x[rng.choice(len(x), size=min(len(x), max_rows), replace=False)]
    return float(np.median(pdist(rows)))


def mmd_rbf(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    """Squared maximum mean discrepancy with an RBF kernel (unbiased estimate).

    About 0 when x and y come from the same distribution, larger when they differ.
    """
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.exp(-cdist(a, b, "sqeuclidean") / (2 * bandwidth ** 2))
    k_xx, k_yy, k_xy = kernel(x, x), kernel(y, y), kernel(x, y)
    n, m = len(x), len(y)
    same_x = (k_xx.sum() - np.trace(k_xx)) / (n * (n - 1))     # leave out each point compared with itself
    same_y = (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1))
    return float(same_x + same_y - 2 * k_xy.mean())


def mean_pairwise_distance(x: np.ndarray) -> float:
    """Average Euclidean distance between two rows: a simple measure of diversity."""
    return float(pdist(x).mean())


def covered(real: np.ndarray, fake: np.ndarray, k: int = 5) -> np.ndarray:
    """For every real day: is at least one fake day inside its k-nearest-neighbour ball? (Naeem et al., 2020)

    The ball reaches the k-th nearest OTHER real day. The mean of this array is the 'coverage';
    a collapsed generator covers only a few real days.
    """
    radius = NearestNeighbors(n_neighbors=k + 1).fit(real).kneighbors(real)[0][:, -1]   # neighbour 0 is the day itself
    return nearest_distance(real, fake) <= radius


def nearest_distance(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Distance from each row of x to its closest row in reference."""
    return NearestNeighbors(n_neighbors=1).fit(reference).kneighbors(x)[0][:, 0]
