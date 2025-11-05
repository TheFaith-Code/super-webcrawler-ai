from firecrawl import FirecrawlApp
from sentence_transformers import SentenceTransformer
import numpy as np
import os

class WebEnv:
    def __init__(self, start_url, goal):
        self.app = FirecrawlApp(api_key= os.getenv("FC_TOKEN"))  # Already inserted
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.goal = goal
        self.current_url = start_url

    def reset(self):
        return self._get_state()

    def step(self, action, links):
        if action < len(links):
            self.current_url = links[action]
        state = self._get_state()
        data = self.app.scrape_url(self.current_url)
        markdown = data['markdown'][:2000]
        reward = 10 if self.goal.lower() in markdown.lower() else -0.1
        done = self.goal.lower() in markdown.lower()
        return state, reward, done, {'markdown': markdown}

    def _get_state(self):
        data = self.app.scrape_url(self.current_url)
        return self.embedder.encode(data['markdown'][:2000])

    def _extract_links(self, markdown):
        return [line.split('](')[1][:-1] for line in markdown.split('\n') if '](' in line]