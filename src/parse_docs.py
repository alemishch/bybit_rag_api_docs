import requests
from bs4 import BeautifulSoup
import json
from urllib.parse import urljoin, urlparse
import time
from collections import deque
import os

BASE_URL = "https://bybit-exchange.github.io/docs/v5/"
SEED_URL = "https://bybit-exchange.github.io/docs/v5/intro"

def get_all_doc_urls():
    """Crawl the documentation site to find all unique page URLs under /docs/v5/"""
    to_visit = deque([SEED_URL])
    visited = set()
    doc_urls = set()

    while to_visit:
        url = to_visit.popleft()
        if url in visited:
            continue
        visited.add(url)
        print(f"Crawling {url}...")

        try:
            response = requests.get(url, timeout=5)
            if response.status_code != 200:
                continue
            soup = BeautifulSoup(response.text, 'html.parser')

            for a in soup.find_all('a', href=True):
                href = a['href']
                # Remove fragment if any
                if '#' in href:
                    href = href.split('#')[0]
                full_url = urljoin(url, href)
                parsed = urlparse(full_url)
                if full_url.startswith(BASE_URL) and full_url not in visited and full_url not in to_visit:
                    to_visit.append(full_url)
                    doc_urls.add(full_url)

            time.sleep(1)
        except Exception as e:
            print(f"Error crawling {url}: {e}")

    print(f"Found {len(doc_urls)} unique documentation URLs.")
    return sorted(doc_urls)

def scrape_page(url):
    """Scrape content from a single documentation page"""
    try:
        response = requests.get(url, timeout=5)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract main content - adjust selectors as needed
        content = soup.find('main') or soup.find('article') or soup.find('div', class_='theme-doc-markdown')
        
        if content:
            text = content.get_text(separator='\n', strip=True)
            
            parsed = urlparse(url)
            path = parsed.path.replace('/docs/v5/', '')
            parts = path.split('/')
            category = parts[0] if parts else 'introduction'
            
            return {
                "text": text,
                "metadata": {
                    "source": "bybit_docs",
                    "category": category,
                    "url": url,
                    "title": soup.title.string.strip() if soup.title else f"Bybit {category.title()}"
                }
            }
    except Exception as e:
        print(f"Error scraping {url}: {e}")
    return None

def main():
    all_data = []
    doc_urls = get_all_doc_urls()
    
    for url in doc_urls:
        print(f"Scraping {url}...")
        data = scrape_page(url)
        if data:
            all_data.append(data)
        time.sleep(2)
    
    os.makedirs('data', exist_ok=True)
    with open('data/bybit_docs.json', 'w', encoding='utf-8') as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    print(f"Scraped {len(all_data)} pages")

if __name__ == "__main__":
    main()