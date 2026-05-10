import torch
import config

class GaussianDiffusion:
    def __init__(self, beta_start, beta_end, timesteps, device):
        self.b_t = config.BETA1 + ((config.BETA2 - config.BETA1) * torch.linspace(0, 1, config.TIMESTEPS + 1, device=device))
        self.a_t = 1 - self.b_t
        self.ab_t = torch.cumsum(self.a_t.log(), dim=0).exp()
        self.ab_t[0] = 1

    def perturb_input(self, x, t, noise):
        return self.ab_t.sqrt()[t, None, None, None] * x + (1 - self.ab_t[t, None, None, None]).sqrt() * noise

    def denoise_ddim(self, x, t, t_prev, pred_noise):
        ab = self.ab_t[t]
        if t_prev == -1:
            ab_prev = torch.tensor(1.0, device=config.DEVICE)
        else:
            ab_prev = self.ab_t[t_prev]

        x0_pred = ab_prev.sqrt() / ab.sqrt() * (x - (1 - ab).sqrt() * pred_noise)
        dir_xt = (1 - ab_prev).sqrt() * pred_noise

        return x0_pred + dir_xt

    @torch.no_grad()
    def sample_ddim(self, model, n_sample, n):
        # x_T ~ N(0, 1), sample initial noise
        samples = torch.randn(n_sample, 3, config.HEIGHT, config.HEIGHT).to(config.DEVICE)

        # array to keep track of generated steps for plotting
        step_size = config.TIMESTEPS // n
        for i in range(config.TIMESTEPS - 1, -1, -step_size):
            print(f'sampling timestep {i:3d}', end='\r')

            # reshape time tensor
            t = torch.full((n_sample,), i).to(config.DEVICE)

            eps = model(samples, t)  # predict noise e_(x_t,t)
            samples = self.denoise_ddim(samples, i, i - step_size, eps)

        samples = (samples + 1.0) / 2.0
        samples = samples.clip(0, 1)
        return samples