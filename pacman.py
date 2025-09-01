"""
Multi-Agent Pac-Man (PettingZoo Parallel API + Pygame render)
Fully free & OSS, designed to run on MacBook (CPU) without paid APIs.

Agents:
  - "pacman"
  - "ghost_0", "ghost_1", "ghost_2"

Observation (per agent):
  Pac-Man -> 6 x (2R+1) x (2R+1) local crop (R = vision radius)
  Ghosts  -> 6 x H x W full-grid view
  Channels: [walls, pellets, power, pacman, ghosts, frightened_timer (all-ones * frac)]

Actions (Discrete(5)):
  0: stay, 1: up, 2: down, 3: left, 4: right

Rewards (dense + events):
  Pac-Man: +1 pellet, +5 power, +10 eat frightened ghost, +50 clear level,
           -100 caught, -0.01 step
  Ghosts : +10 (shared) if Pac-Man caught, -10 if eaten while frightened,
           -0.01 step

Termination:
  - Pac-Man caught OR all pellets eaten OR step_limit reached (truncation)

Usage (random demo):
  pip install numpy pygame gymnasium pettingzoo
  python marl_pacman_env.py  # opens Pygame window, random actions

The environment is self-contained. RL training (RLlib/PPO) can be added later.
"""
from __future__ import annotations

import math
import sys
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pygame
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv

# ----------------------------------
# Map definition (15x11 grid)
#   '#' wall, ' ' empty, 'o' power pellet, 'P' pacman spawn, 'G' ghost spawn
# Pellets will auto-fill all empty spaces except spawns and the lair.
# ----------------------------------
DEFAULT_GRID = [
    "###############",
    "#P     #     o#",
    "# ### ##### # #",
    "# #         # #",
    "# # ### ### # #",
    "#   #  G  #   #",
    "# # ### ### # #",
    "# #         # #",
    "# # ##### ### #",
    "#o      #     #",
    "###############",
]

# Colors (RGB)
BLUE = (33, 85, 205)
YELLOW = (255, 215, 0)
RED = (220, 68, 67)
GREEN = (67, 220, 124)
PURPLE = (160, 90, 220)
WHITE = (245, 245, 245)
BLACK = (15, 15, 18)
GREY = (60, 60, 70)

ACTIONS = {
    0: (0, 0),   # stay
    1: (-1, 0),  # up
    2: (1, 0),   # down
    3: (0, -1),  # left
    4: (0, 1),   # right
}

@dataclass
class Entity:
    r: int
    c: int

class PacmanParallelEnv(ParallelEnv):
    metadata = {
        "name": "marl_pacman_v0",
        "render_modes": ["human", "rgb_array", "none"],
        "is_parallel": True,
        "render_fps": 30,
    }

    def __init__(
        self,
        grid: Optional[List[str]] = None,
        *,
        render_mode: str = "none",
        vision_radius: int = 3,
        max_steps: int = 600,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.grid_strs = grid if grid is not None else DEFAULT_GRID
        self.H = len(self.grid_strs)
        self.W = len(self.grid_strs[0])
        assert all(len(row) == self.W for row in self.grid_strs), "Grid must be rectangular"

        self.render_mode = render_mode
        self.vision = vision_radius
        self.max_steps = max_steps
        self.np_random = np.random.default_rng(seed)

        # Parse map
        self._parse_map()

        # Agents
        self.possible_agents = ["pacman"] + [f"ghost_{i}" for i in range(3)]
        self.agents: List[str] = []

        # Spaces (can differ per agent)
        self._spaces: Dict[str, Tuple[spaces.Space, spaces.Space]] = {}
        for a in self.possible_agents:
            if a == "pacman":
                obs_shape = (6, 2 * self.vision + 1, 2 * self.vision + 1)
            else:
                obs_shape = (6, self.H, self.W)
            self._spaces[a] = (
                spaces.Discrete(5),
                spaces.Box(low=0.0, high=1.0, shape=obs_shape, dtype=np.float32),
            )

        # Pygame
        self._screen = None
        self._clock = None
        self._cell = 32  # pixels per grid cell

        # --- Playback controls (defaults are slow for easier observation) ---
        self.render_fps = 6          # frames per second (use -/= to adjust)
        self.step_delay_ms = 150     # per-step delay in ms (use [ and ] to adjust)
        self._paused = False         # space to pause/resume

        # Episode state
        self._reset_state()

    # ------------- PettingZoo API -------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self._reset_state()
        self.agents = self.possible_agents[:]
        obs = {a: self._observe(a) for a in self.agents}
        info = {a: {} for a in self.agents}
        if self.render_mode == "human":
            self.render()
        return obs, info

    def step(self, actions: Dict[str, int]):
        if not self.agents:
            raise RuntimeError("Environment has terminated. Call reset().")

        self.step_count += 1
        rewards = {a: -0.01 for a in self.agents}  # living penalty
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}

        # --- Move entities
        # Pac-Man moves first (convention)
        if "pacman" in actions:
            self._attempt_move("pacman", actions.get("pacman", 0))

        # Then ghosts
        for g in self.ghost_ids:
            if g in actions:
                self._attempt_move(g, actions.get(g, 0))

        # --- Pellet / Power pellet consumption
        pr, pc = self.entities["pacman"].r, self.entities["pacman"].c
        if self.pellets[pr, pc]:
            self.pellets[pr, pc] = 0
            rewards["pacman"] += 1.0
            self.pellets_left -= 1
            infos["pacman"]["event"] = "pellet"
        if self.power[pr, pc]:
            self.power[pr, pc] = 0
            rewards["pacman"] += 5.0
            self.frightened_timer = self.frightened_duration
            infos["pacman"]["event"] = "power"

        # --- Collisions
        caught = False
        eaten_ghosts: List[str] = []
        for gid in self.ghost_ids:
            gr, gc = self.entities[gid].r, self.entities[gid].c
            if gr == pr and gc == pc:
                if self.frightened_timer > 0:
                    # Pac-Man eats ghost
                    rewards["pacman"] += 10.0
                    rewards[gid] = rewards.get(gid, -0.01) - 10.0
                    eaten_ghosts.append(gid)
                    infos[gid]["event"] = "eaten"
                else:
                    # Pac-Man is caught
                    caught = True

        for gid in eaten_ghosts:
            self._respawn_ghost(gid)

        if caught:
            rewards["pacman"] -= 100.0
            for gid in self.ghost_ids:
                rewards[gid] = rewards.get(gid, -0.01) + 10.0
                infos[gid]["event"] = "capture"
            # Terminate episode
            for a in self.agents:
                terminations[a] = True
            self.agents = []
        else:
            # Victory: all pellets cleared
            if self.pellets_left == 0:
                rewards["pacman"] += 50.0
                for gid in self.ghost_ids:
                    rewards[gid] = rewards.get(gid, -0.01) - 10.0
                for a in self.agents:
                    terminations[a] = True
                self.agents = []

        # Timer decay
        if self.frightened_timer > 0:
            self.frightened_timer -= 1

        # Truncation by step limit
        if self.agents and self.step_count >= self.max_steps:
            for a in self.agents:
                truncations[a] = True
            self.agents = []

        # Observations (if not terminated)
        obs = {a: self._observe(a) for a in (self.possible_agents if not self.agents else self.agents)}

        if self.render_mode == "human":
            self.render()

        return obs, rewards, terminations, truncations, infos

    def render(self):
        if self.render_mode == "none":
            return
        if self._screen is None:
            pygame.init()
            self._clock = pygame.time.Clock()
            w = self.W * self._cell
            h = self.H * self._cell
            flags = 0
            if self.render_mode == "human":
                self._screen = pygame.display.set_mode((w, h))
                pygame.display.set_caption("MARL Pac-Man")
            else:
                self._screen = pygame.Surface((w, h))

        # Event pump (so macOS window stays responsive)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self._paused = not self._paused
                elif event.key == pygame.K_MINUS:  # slower FPS
                    self.render_fps = max(1, self.render_fps - 1)
                elif event.key == pygame.K_EQUALS:  # faster FPS
                    self.render_fps = min(60, self.render_fps + 1)
                elif event.key == pygame.K_LEFTBRACKET:  # more delay
                    self.step_delay_ms = min(2000, self.step_delay_ms + 50)
                elif event.key == pygame.K_RIGHTBRACKET:  # less delay
                    self.step_delay_ms = max(0, self.step_delay_ms - 50)

        self._screen.fill(BLACK)

        # Draw tiles
        for r in range(self.H):
            for c in range(self.W):
                x, y = c * self._cell, r * self._cell
                if self.walls[r, c]:
                    pygame.draw.rect(self._screen, BLUE, (x, y, self._cell, self._cell))
                else:
                    pygame.draw.rect(self._screen, GREY, (x, y, self._cell, self._cell), 1)
                if self.pellets[r, c]:
                    pygame.draw.circle(self._screen, WHITE, (x + self._cell // 2, y + self._cell // 2), 3)
                if self.power[r, c]:
                    pygame.draw.circle(self._screen, WHITE, (x + self._cell // 2, y + self._cell // 2), 7, 2)

        # Frightened tint
        if self.frightened_timer > 0:
            alpha = min(150, 50 + 100 * (self.frightened_timer / self.frightened_duration))
            overlay = pygame.Surface((self.W * self._cell, self.H * self._cell), pygame.SRCALPHA)
            overlay.fill((30, 30, 120, int(alpha)))
            self._screen.blit(overlay, (0, 0))

        # Draw entities
        pr, pc = self.entities["pacman"].r, self.entities["pacman"].c
        self._draw_circle(pc, pr, YELLOW, radius=12)

        ghost_colors = [RED, GREEN, PURPLE]
        for i, gid in enumerate(self.ghost_ids):
            gr, gc = self.entities[gid].r, self.entities[gid].c
            color = (120, 180, 255) if self.frightened_timer > 0 else ghost_colors[i % len(ghost_colors)]
            self._draw_circle(gc, gr, color, radius=12)

        if self.render_mode == "human":
            pygame.display.flip()

            # Pause loop (space to toggle)
            while self._paused:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit(0)
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            self._paused = False
                        elif event.key == pygame.K_MINUS:
                            self.render_fps = max(1, self.render_fps - 1)
                        elif event.key == pygame.K_EQUALS:
                            self.render_fps = min(60, self.render_fps + 1)
                        elif event.key == pygame.K_LEFTBRACKET:
                            self.step_delay_ms = min(2000, self.step_delay_ms + 50)
                        elif event.key == pygame.K_RIGHTBRACKET:
                            self.step_delay_ms = max(0, self.step_delay_ms - 50)
                pygame.time.wait(50)

            # Adjustable delay + FPS cap
            if self.step_delay_ms > 0:
                pygame.time.wait(self.step_delay_ms)
            self._clock.tick(self.render_fps)

    def close(self):
        if self._screen is not None:
            pygame.display.quit()
            pygame.quit()
            self._screen = None
            self._clock = None

    # ------------- Spaces -------------
    def observation_space(self, agent: str):
        return self._spaces[agent][1]

    def action_space(self, agent: str):
        return self._spaces[agent][0]

    # ------------- Helpers -------------
    def _parse_map(self):
        H, W = self.H, self.W
        walls = np.zeros((H, W), dtype=np.int8)
        pellets = np.zeros((H, W), dtype=np.int8)
        power = np.zeros((H, W), dtype=np.int8)
        pac_spawn = None
        ghost_spawns: List[Tuple[int, int]] = []
        for r, row in enumerate(self.grid_strs):
            for c, ch in enumerate(row):
                if ch == '#':
                    walls[r, c] = 1
                elif ch == 'o':
                    power[r, c] = 1
                elif ch == 'P':
                    pac_spawn = (r, c)
                elif ch == 'G':
                    ghost_spawns.append((r, c))
                # pellets filled later
        # auto-fill pellets: any open cell that is not wall, not spawn, not power
        for r in range(H):
            for c in range(W):
                if walls[r, c]:
                    continue
                if power[r, c]:
                    continue
                if pac_spawn == (r, c) or (r, c) in ghost_spawns:
                    continue
                pellets[r, c] = 1

        self.base_walls = walls
        self.base_pellets = pellets
        self.base_power = power
        self.base_pac_spawn = pac_spawn if pac_spawn is not None else (1, 1)
        # ensure 3 ghosts (duplicate spawn if fewer in map)
        if not ghost_spawns:
            ghost_spawns = [(self.H // 2, self.W // 2)]
        while len(ghost_spawns) < 3:
            ghost_spawns.append(ghost_spawns[-1])
        self.base_ghost_spawns = ghost_spawns[:3]

    def _reset_state(self):
        self.walls = self.base_walls.copy()
        self.pellets = self.base_pellets.copy()
        self.power = self.base_power.copy()
        self.pellets_left = int(self.pellets.sum()) + int(self.power.sum())

        self.entities: Dict[str, Entity] = {
            "pacman": Entity(*self.base_pac_spawn),
        }
        for i, (r, c) in enumerate(self.base_ghost_spawns):
            self.entities[f"ghost_{i}"] = Entity(r, c)
        self.ghost_ids = [f"ghost_{i}" for i in range(3)]

        self.frightened_duration = 40  # steps
        self.frightened_timer = 0
        self.step_count = 0

    def _attempt_move(self, agent: str, action: int):
        dr, dc = ACTIONS.get(int(action) if isinstance(action, (int, np.integer)) else 0, (0, 0))
        ent = self.entities[agent]
        nr, nc = ent.r + dr, ent.c + dc
        if 0 <= nr < self.H and 0 <= nc < self.W and not self.walls[nr, nc]:
            ent.r, ent.c = nr, nc
        # else: hits wall -> stays in place

    def _respawn_ghost(self, gid: str):
        idx = int(gid.split('_')[1])
        r, c = self.base_ghost_spawns[idx]
        self.entities[gid].r = r
        self.entities[gid].c = c

    def _observe(self, agent: str) -> np.ndarray:
        # Build 5/6-channel grid first (H x W)
        pac_layer = np.zeros((self.H, self.W), dtype=np.float32)
        ghosts_layer = np.zeros((self.H, self.W), dtype=np.float32)
        pr, pc = self.entities["pacman"].r, self.entities["pacman"].c
        pac_layer[pr, pc] = 1.0
        for gid in self.ghost_ids:
            gr, gc = self.entities[gid].r, self.entities[gid].c
            ghosts_layer[gr, gc] = 1.0

        frightened_frac = float(self.frightened_timer / max(1, self.frightened_duration))
        fright_layer = np.full((self.H, self.W), frightened_frac, dtype=np.float32)

        stack = np.stack([
            self.walls.astype(np.float32),
            self.pellets.astype(np.float32),
            self.power.astype(np.float32),
            pac_layer,
            ghosts_layer,
            fright_layer,
        ], axis=0)  # (6, H, W)

        if agent == "pacman":
            R = self.vision
            r0, c0 = pr, pc
            r1, r2 = r0 - R, r0 + R + 1
            c1, c2 = c0 - R, c0 + R + 1
            # pad if crop goes out of bounds
            pad_top = max(0, -r1)
            pad_left = max(0, -c1)
            pad_bot = max(0, r2 - self.H)
            pad_right = max(0, c2 - self.W)
            cropped = stack[:, max(0, r1):min(self.H, r2), max(0, c1):min(self.W, c2)]
            if any([pad_top, pad_left, pad_bot, pad_right]):
                cropped = np.pad(
                    cropped,
                    ((0, 0), (pad_top, pad_bot), (pad_left, pad_right)),
                    mode="constant",
                    constant_values=((0,), (1,), (1,)),  # walls on pad borders
                )
            return cropped.astype(np.float32)
        else:
            return stack.astype(np.float32)

    def _draw_circle(self, c: int, r: int, color: Tuple[int, int, int], radius: int = 12):
        x = c * self._cell + self._cell // 2
        y = r * self._cell + self._cell // 2
        pygame.draw.circle(self._screen, color, (x, y), radius)


# ------------------ Demo ------------------

def random_demo(render_mode: str = "human", steps: int = 800):
    env = PacmanParallelEnv(render_mode=render_mode)
    obs, info = env.reset()
    total = {a: 0.0 for a in env.possible_agents}
    try:
        while True:
            actions = {a: env.action_space(a).sample() for a in env.possible_agents if a in env.agents}
            obs, rew, term, trunc, info = env.step(actions)
            for a, r in rew.items():
                total[a] = total.get(a, 0.0) + r
            if not env.agents:
                break
        print("Episode finished. Total rewards:")
        for a, r in total.items():
            print(f"  {a}: {r:.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    # Run a quick random roll-out with Pygame rendering.
    random_demo(render_mode="human", steps=800)
