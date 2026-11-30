import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T


# =====================================================================
# 1. Standard CIFAR-10 DataLoaders
# =====================================================================
def get_cifar10_dataloaders(root: str = "./data", batch_size: int = 128, num_workers: int = 2):
    """
    Creates standard CIFAR-10 training and test DataLoaders with
    canonical normalization and basic training augmentations.
    """
    normalize = T.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )

    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize,
    ])

    test_transform = T.Compose([
        T.ToTensor(),
        normalize,
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=root, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader


# =====================================================================
# 2. Parade of Experts Architecture (CIFAR-10)
# =====================================================================
class ResidualConvBlock(nn.Module):
    """Residual convolutional block with optional spatial downsampling."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ConvPotatoEncoder(nn.Module):
    """Encodes a 3x32x32 CIFAR-10 image into the initial 1D potato vector z_0."""
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            # 32x32
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            ResidualConvBlock(64, 64, stride=1),
            # 16x16
            ResidualConvBlock(64, 128, stride=2),
            # 8x8
            ResidualConvBlock(128, 256, stride=2),
            # 4x4
            ResidualConvBlock(256, 256, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class Expert(nn.Module):
    """
    A single specialized expert that processes the 1D potato and applies
    a gated residual update to preserve core state information.
    """
    def __init__(self, d_model: int = 256, d_hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_model)
        )
        self.gate = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        delta = self.net(z)
        g = torch.sigmoid(self.gate(torch.cat([z, delta], dim=-1)))
        return self.norm(z + g * delta)


class ParadeController(nn.Module):
    """
    Central controller that inspects the potato at step t and produces:
      1. Class inference logits
      2. Halting confidence probability
      3. Expert routing logits
    """
    def __init__(self, d_model: int = 256, num_classes: int = 10, num_experts: int = 8, max_steps: int = 4):
        super().__init__()
        self.step_embed = nn.Embedding(max_steps + 1, d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        self.router = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, num_experts)
        )
        self.halter = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

    def classify_only(self, z: torch.Tensor, step: int) -> torch.Tensor:
        """Evaluates only the classifier head on candidate potatoes."""
        step_idx = torch.tensor(step, device=z.device)
        z_step = z + self.step_embed(step_idx)
        return self.classifier(z_step)

    def forward(self, z: torch.Tensor, step: int):
        step_idx = torch.tensor(step, device=z.device)
        z_step = z + self.step_embed(step_idx)

        logits = self.classifier(z_step)
        halt_logit = self.halter(z_step).squeeze(-1)
        router_logits = self.router(z_step)
        return logits, halt_logit, router_logits


class ParadeOfExpertsCIFAR(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        num_classes: int = 10,
        num_experts: int = 8,
        max_steps: int = 3,
        min_steps: int = 0
    ):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.num_experts = num_experts
        self.max_steps = max_steps
        self.min_steps = min_steps

        self.encoder = ConvPotatoEncoder(d_model)
        self.controller = ParadeController(d_model, num_classes, num_experts, max_steps)
        self.experts = nn.ModuleList([
            Expert(d_model, d_model * 2) for _ in range(num_experts)
        ])

    def forward_train_wta(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        halt_gamma: float = 3.0,
        router_sample_prob: float = 0.0
    ):
        """
        Oracle-Guided Winner-Take-All (WTA) Training Pass (Conscience-Free):
          - Evaluates ALL experts at each step without artificial frequency handicaps.
          - Tracks Marginal Regret (2nd-best loss minus 1st-best loss) and Win Error Load
            for evolutionary culling and niche splitting at the end of the epoch.
        """
        B = x.size(0)
        batch_indices = torch.arange(B, device=x.device)

        # 1. Encode initial potato z_0
        z = self.encoder(x)

        # Initial controller evaluation at step 0
        logits_0, halt_logit_0, router_logits_0 = self.controller(z, step=0)
        loss_t = F.cross_entropy(logits_0, labels, reduction="none")  # (B,)

        # Progressive step weights: weight later passes higher so experts learn deep refinement
        step_weights = [0.5 + 0.5 * s for s in range(self.max_steps + 1)]
        weight_sum = sum(step_weights)

        total_task_loss = step_weights[0] * loss_t.mean()
        total_router_loss = torch.tensor(0.0, device=x.device)
        total_halt_loss = torch.tensor(0.0, device=x.device)

        router_correct = 0
        total_routed = 0

        # Evolutionary fitness trackers across all passes in this batch
        batch_win_counts = torch.zeros(self.num_experts, device=x.device)
        batch_regret = torch.zeros(self.num_experts, device=x.device)
        batch_win_losses = torch.zeros(self.num_experts, device=x.device)

        curr_logits = logits_0
        curr_halt_logit = halt_logit_0
        curr_router_logits = router_logits_0
        curr_loss = loss_t

        for step in range(self.max_steps):
            # 2. Pass current potato z to ALL experts in parallel: (B, N, d_model)
            candidate_potatoes = torch.stack([exp(z) for exp in self.experts], dim=1)

            # 3. Classify all candidate potatoes at step + 1: (B, N, num_classes)
            candidate_logits = self.controller.classify_only(candidate_potatoes, step=step + 1)

            # 4. Evaluate Cross-Entropy loss for every expert per sample (without grad for selection)
            with torch.no_grad():
                flat_logits = candidate_logits.reshape(B * self.num_experts, self.num_classes)
                flat_labels = labels.unsqueeze(1).expand(B, self.num_experts).reshape(-1)
                candidate_losses = F.cross_entropy(flat_logits, flat_labels, reduction="none")
                candidate_losses = candidate_losses.view(B, self.num_experts)  # (B, N)

                # Pure WTA selection + Top-2 lookahead for Marginal Regret (handles num_experts == 1)
                if self.num_experts > 1:
                    top2_losses, top2_indices = torch.topk(candidate_losses, k=2, dim=1, largest=False)
                    best_expert_idx = top2_indices[:, 0]  # (B,)
                    min_next_loss = top2_losses[:, 0]     # (B,)
                    second_best_loss = top2_losses[:, 1]  # (B,)
                    # Marginal Regret: how much worse the batch loss would be without the winning expert
                    sample_regret = (second_best_loss - min_next_loss).clamp(min=0.0)
                else:
                    best_expert_idx = torch.zeros(B, dtype=torch.long, device=x.device)
                    min_next_loss = candidate_losses[:, 0]
                    # With only 1 expert, the fallback is not running an expert (curr_loss)
                    sample_regret = (curr_loss - min_next_loss).clamp(min=0.0)

                # Accumulate evolutionary statistics per expert
                batch_win_counts.scatter_add_(0, best_expert_idx, torch.ones_like(min_next_loss))
                batch_regret.scatter_add_(0, best_expert_idx, sample_regret)
                batch_win_losses.scatter_add_(0, best_expert_idx, min_next_loss)

                # Smooth exponential Oracle halting target: y_halt = exp(-g * L_t)
                oracle_halt_target = torch.exp(-halt_gamma * curr_loss).clamp(0.0, 1.0)

            # 5. Train the Router using the winning expert as ground-truth target
            step_router_loss = F.cross_entropy(curr_router_logits, best_expert_idx)
            total_router_loss = total_router_loss + step_router_loss

            # Track Router accuracy against the Oracle
            router_preds = curr_router_logits.argmax(dim=-1)
            router_correct += (router_preds == best_expert_idx).sum().item()
            total_routed += B

            # 6. Train the Halting Gate against the smooth Oracle Halting Target
            step_halt_loss = F.binary_cross_entropy_with_logits(curr_halt_logit, oracle_halt_target)
            total_halt_loss = total_halt_loss + step_halt_loss

            # 7. Select winning potato for task loss, with Scheduled Sampling for the next step's state
            winning_logits = candidate_logits[batch_indices, best_expert_idx]  # (B, num_classes)
            winning_loss = F.cross_entropy(winning_logits, labels, reduction="none")
            total_task_loss = total_task_loss + step_weights[step + 1] * winning_loss.mean()

            if router_sample_prob > 0.0 and step < self.max_steps - 1:
                use_router_mask = torch.rand(B, device=x.device) < router_sample_prob
                next_expert_idx = torch.where(use_router_mask, router_preds, best_expert_idx)
                z = candidate_potatoes[batch_indices, next_expert_idx]
                step_next_logits = candidate_logits[batch_indices, next_expert_idx]
                curr_loss = F.cross_entropy(step_next_logits.detach(), labels, reduction="none")
            else:
                z = candidate_potatoes[batch_indices, best_expert_idx]
                curr_loss = winning_loss.detach()

            # Prepare controller outputs for the next step
            if step < self.max_steps - 1:
                curr_logits, curr_halt_logit, curr_router_logits = self.controller(z, step=step + 1)
            else:
                curr_logits = winning_logits

        # Normalize losses across steps
        total_task_loss = total_task_loss / weight_sum
        total_router_loss = total_router_loss / self.max_steps
        total_halt_loss = total_halt_loss / self.max_steps

        metrics = {
            "task_loss": total_task_loss.item(),
            "router_loss": total_router_loss.item(),
            "halt_loss": total_halt_loss.item(),
            "router_oracle_acc": router_correct / max(1, total_routed),
            "final_acc": (curr_logits.argmax(dim=-1) == labels).float().mean().item(),
            "batch_win_counts": batch_win_counts.detach(),
            "batch_regret": batch_regret.detach(),
            "batch_win_losses": batch_win_losses.detach(),
        }

        return total_task_loss, total_router_loss, total_halt_loss, metrics

    @torch.no_grad()
    def evolve_experts(
        self,
        epoch_regret: torch.Tensor,
        epoch_win_losses: torch.Tensor,
        epoch_win_counts: torch.Tensor,
        optimizer: torch.optim.Optimizer = None,
        mutation_std: float = 0.02,
        min_regret_share: float = 0.01
    ):
        """
        Culls the weakest (dead/redundant) expert if its share of total marginal regret
        falls below `min_regret_share` (1%) and replaces it with a mutated offspring
        of the most overburdened (highest cumulative win-loss) expert.
        """
        if self.num_experts <= 1:
            return None  # Cannot cull or split niches when there is only 1 expert

        total_regret = epoch_regret.sum().clamp(min=1e-6)
        regret_shares = epoch_regret / total_regret

        # 1. Identify the weakest expert
        dead_idx = torch.argmin(regret_shares).item()
        if regret_shares[dead_idx].item() >= min_regret_share:
            print(f"Epoch Evolution: No expert below {min_regret_share*100:.2f}% regret share; no culling performed.")
            return None  # All experts are contributing unique value; no culling needed
        else:
            print(f"Epoch Evolution: Culling Expert {dead_idx} with {regret_shares[dead_idx].item()*100:.2f}% regret share.")

        # 2. Identify the most overburdened parent (must have above-average win volume)
        min_parent_wins = epoch_win_counts.sum() / (self.num_experts * 2.0)
        valid_parents = epoch_win_counts > min_parent_wins
        valid_parents[dead_idx] = False
        if not valid_parents.any():
            return None

        parent_scores = torch.where(
            valid_parents,
            epoch_win_losses,
            torch.tensor(-1.0, device=epoch_win_losses.device)
        )
        parent_idx = torch.argmax(parent_scores).item()
        print(f"Epoch Evolution: Expert {parent_idx} selected as parent for Expert {dead_idx} replacement.")

        # 3. Clone parent weights into dead expert slot and apply layer-scaled Gaussian mutation
        parent_expert = self.experts[parent_idx]
        child_expert = self.experts[dead_idx]

        for (name, p_param), (_, c_param) in zip(parent_expert.named_parameters(), child_expert.named_parameters()):
            c_param.data.copy_(p_param.data)
            scale = p_param.data.std().clamp(min=1e-4) if p_param.dim() >= 2 else 1.0
            # Mutate the gate slightly more so child & parent immediately diverge in feature attention
            mut_rate = mutation_std * (1.5 if "gate" in name else 1.0)
            c_param.data.add_(torch.randn_like(c_param) * scale * mut_rate)

            # Reset AdamW momentum/variance buffers for the newborn expert
            if optimizer is not None and c_param in optimizer.state:
                optimizer.state[c_param].clear()

        # 4. Router Weight Inheritance: copy parent's routing head row to child with slight noise
        router_head = self.controller.router[-1]
        router_head.weight[dead_idx].copy_(router_head.weight[parent_idx])
        router_head.weight[dead_idx].add_(
            torch.randn_like(router_head.weight[dead_idx]) * 0.01
        )
        router_head.bias[dead_idx].copy_(router_head.bias[parent_idx])

        return {
            "culled": dead_idx,
            "culled_regret_share": regret_shares[dead_idx].item(),
            "parent": parent_idx,
            "parent_win_share": (epoch_win_counts[parent_idx] / epoch_win_counts.sum().clamp(min=1.0)).item()
        }

    @torch.no_grad()
    def forward_inference(self, x: torch.Tensor, threshold: float = 0.95, min_steps: int = 0):
        """
        Test-Time Inference:
          - No ground-truth labels or all-expert lookahead.
          - Controller halts early when confidence >= threshold (after min_steps).
          - Otherwise routes each sample ONLY to the top-1 predicted expert.
        """
        B = x.size(0)
        z = self.encoder(x)

        final_logits = torch.zeros(B, self.num_classes, device=x.device)
        active_mask = torch.ones(B, dtype=torch.bool, device=x.device)
        steps_taken = torch.zeros(B, device=x.device)

        for step in range(self.max_steps + 1):
            logits, halt_logit, router_logits = self.controller(z, step=step)
            halt_prob = torch.sigmoid(halt_logit)

            # Combine learned halt_prob with max class probability
            probs = F.softmax(logits, dim=-1)
            max_prob = probs.max(dim=-1).values
            combined_conf = torch.minimum(halt_prob, max_prob)

            if step == self.max_steps:
                just_halted = active_mask
            elif step < min_steps:
                just_halted = torch.zeros(B, dtype=torch.bool, device=x.device)
            else:
                just_halted = active_mask & (combined_conf >= threshold)

            final_logits[just_halted] = logits[just_halted]
            active_mask = active_mask & (~just_halted)

            if not active_mask.any() or step == self.max_steps:
                break

            steps_taken[active_mask] += 1.0

            # Route active potatoes ONLY to their predicted top-1 expert
            chosen_experts = router_logits.argmax(dim=-1)  # (B,)
            z_next = z.clone()

            for exp_idx in range(self.num_experts):
                sample_mask = active_mask & (chosen_experts == exp_idx)
                if sample_mask.any():
                    z_next[sample_mask] = self.experts[exp_idx](z[sample_mask])

            z = z_next

        return final_logits, steps_taken


# =====================================================================
# 3. Training & Evaluation Loop
# =====================================================================
def evaluate_cifar10(model: ParadeOfExpertsCIFAR, loader: DataLoader, device: torch.device, threshold: float = 0.95):
    """
    Evaluates accuracy, average expert passes per image, and the breakdown
    of how many images halted at each step on standard CIFAR-10.
    """
    model.eval()
    correct = 0
    total = 0
    total_steps = 0.0
    step_counts = torch.zeros(model.max_steps + 1, device=device)

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, steps_taken = model.forward_inference(images, threshold=threshold, min_steps=model.min_steps)

            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_steps += steps_taken.sum().item()

            step_counts_batch = torch.bincount(steps_taken.long(), minlength=model.max_steps + 1)
            step_counts += step_counts_batch

    avg_steps = total_steps / max(1, total)
    halt_distribution = (step_counts / max(1, total)).cpu().tolist()
    return correct / max(1, total), avg_steps, halt_distribution


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Parade of Experts (WTA + Evolutionary Niche Splitting) on CIFAR-10: {device}")

    # Hyperparameters
    batch_size = 128
    epochs = 25
    lr = 1e-3
    lambda_router = 0.5
    lambda_halt = 0.25

    train_loader, test_loader = get_cifar10_dataloaders(
        root="./data", batch_size=batch_size, num_workers=2
    )

    model = ParadeOfExpertsCIFAR(
        d_model=256,
        num_classes=10,
        num_experts=8,
        max_steps=3
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        # Scheduled sampling: ramp router trajectory sampling from 0.0 -> 0.5 after epoch 5
        router_sample_prob = min(0.5, max(0.0, (epoch - 5) / 15.0))

        running_acc = 0.0
        running_router_acc = 0.0

        # Accumulate epoch-wide evolutionary statistics across all batches
        epoch_win_counts = torch.zeros(model.num_experts, device=device)
        epoch_regret = torch.zeros(model.num_experts, device=device)
        epoch_win_losses = torch.zeros(model.num_experts, device=device)

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            task_loss, router_loss, halt_loss, metrics = model.forward_train_wta(
                images,
                labels,
                router_sample_prob=router_sample_prob
            )

            loss = task_loss + lambda_router * router_loss + lambda_halt * halt_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_acc += metrics["final_acc"]
            running_router_acc += metrics["router_oracle_acc"]

            epoch_win_counts += metrics["batch_win_counts"]
            epoch_regret += metrics["batch_regret"]
            epoch_win_losses += metrics["batch_win_losses"]

        scheduler.step()
        num_batches = len(train_loader)
        test_acc, avg_steps, halt_dist = evaluate_cifar10(model, test_loader, device, threshold=0.90)

        win_dist = (epoch_win_counts / epoch_win_counts.sum().clamp(min=1.0)).cpu().tolist()
        dist_str = ", ".join([f"E{i}:{p:.2f}" for i, p in enumerate(win_dist)])
        halt_str = ", ".join([f"S{s}:{p:.2f}" for s, p in enumerate(halt_dist)])

        # Run evolutionary turnover up until the final 3 fine-tuning epochs
        evo_event = None
        if epoch <= epochs - 3:
            evo_event = model.evolve_experts(
                epoch_regret=epoch_regret,
                epoch_win_losses=epoch_win_losses,
                epoch_win_counts=epoch_win_counts,
                optimizer=optimizer,
                mutation_std=0.02,
                min_regret_share=0.01
            )

        evo_str = (
            f" | [EVO: E{evo_event['culled']}({evo_event['culled_regret_share']*100:.2f}% reg) "
            f"<- E{evo_event['parent']}({evo_event['parent_win_share']*100:.1f}% wins)]"
            if evo_event else ""
        )

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Acc: {running_acc / num_batches:.3f} | "
            f"Router->Oracle Acc: {running_router_acc / num_batches:.3f} | "
            f"Test Acc: {test_acc:.3f} | "
            f"Win Dist: [{dist_str}] | "
            f"Avg Passes: {avg_steps:.2f} ({halt_str}){evo_str}"
        )


if __name__ == "__main__":
    main()