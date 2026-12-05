import os
import threading
import time
import uuid

import requests
import urllib3

# у сбера сертификат минцифры, которого нет в стандартном хранилище windows
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

AUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
API_URL = "https://gigachat.devices.sberbank.ru/api/v1"
KEY_PATH = os.path.expanduser("~/.gigachat_key")


class GigaChat:
    def __init__(self, scope="GIGACHAT_API_PERS"):
        with open(KEY_PATH) as f:
            self.auth_key = f.read().strip()
        self.scope = scope
        self.token = None
        self.expires_at = 0
        self.lock = threading.Lock()

    def _refresh_token(self):
        r = requests.post(
            AUTH_URL,
            headers={"Authorization": "Basic " + self.auth_key, "RqUID": str(uuid.uuid4()),
                     "Content-Type": "application/x-www-form-urlencoded"},
            data={"scope": self.scope},
            verify=False, timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        self.token = data["access_token"]
        self.expires_at = data["expires_at"] / 1000

    def _headers(self):
        with self.lock:
            if self.token is None or time.time() > self.expires_at - 60:
                self._refresh_token()
        return {"Authorization": "Bearer " + self.token}

    def models(self):
        r = requests.get(API_URL + "/models", headers=self._headers(), verify=False, timeout=30)
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    def chat(self, prompt, model="GigaChat", temperature=0.7, max_tokens=1500, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        for attempt in range(5):
            r = requests.post(API_URL + "/chat/completions", headers=self._headers(), json=body,
                              verify=False, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        r.raise_for_status()


if __name__ == "__main__":
    g = GigaChat()
    print(g.models())
    print(g.chat("Напиши одно предложение про осень.", max_tokens=50))
