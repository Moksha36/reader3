# Reader 3

Reader 3 is a local reading app for EPUBs and PDFs. If a word trips you up in a novel, you can save it with the sentence it came from and quiz yourself later. If a textbook explanation doesn't click, you can ask a question about that passage and keep the answer for your next study session.

URL: https://54.85.201.147:8001/

Instructors and teaching assistants can find the login details in the **Additional Notes** section of the **Website 2** submission.

## Instructor reminder on the hosted site

On the host running Nginx, copy `deploy/nginx/instructor.conf` and `deploy/nginx/instructor.html` into `/etc/nginx/reader3/`. Add this line inside the existing HTTPS `server` block for port 8001, alongside the protected `location /` block.

```nginx
include /etc/nginx/reader3/instructor.conf;
```

Run `sudo nginx -t` and, if it succeeds, `sudo systemctl reload nginx`. Open the assignment URL in a private window. **Continue to sign in** should open the existing browser login prompt.

## Run it locally

You'll need [uv](https://docs.astral.sh/uv/) and PostgreSQL. With PostgreSQL running, create the database once.

```sh
createdb reader3
```

If you want AI explanations and notes, add `OPENAI_API_KEY=your_key_here` to a `.env` file in the project folder. Start the reader from that folder.

```sh
uv run server.py
```

## Run with Docker on AWS

This setup runs the reader and PostgreSQL on one EC2 Linux instance using Docker Compose. Use a host with Docker Engine, the Compose plugin, and enough disk space for your books. Allow SSH from your IP. The reader has no login, so the Compose setup keeps it accessible through an SSH tunnel. [AWS SSH setup](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/connect-linux-inst-ssh.html)

1. Copy this branch to the instance and open the project folder. In a fresh checkout, generate a database password once. If you want AI features, also add your `OPENAI_API_KEY` to the same `.env` file.

   ```sh
   (umask 077 && printf 'POSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 32)" >> .env)
   ```

2. Build and start both containers. The health check verifies that the reader can reach PostgreSQL.

   ```sh
   docker compose up --build --detach --wait
   curl --fail http://127.0.0.1:8123/healthz
   ```

3. From your laptop, open a tunnel using your EC2 key, username, and hostname. Keep it running while you read, then open [Reader 3](http://127.0.0.1:18123/).

   ```sh
   ssh -N -L 18123:127.0.0.1:8123 -i /path/to/key.pem user@ec2-host
   ```

The first run starts with an empty library. Docker keeps uploaded books and PostgreSQL data in separate named volumes across container rebuilds. Keep Docker's data on retained EBS storage and back up both volumes before replacing the instance. [AWS EBS storage](https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volumes.html)

## Read and study

Open the [local library](http://127.0.0.1:8123/), click **Add Books**, and upload an EPUB or PDF up to 250 MB. Click the book title to start reading. Scroll through a PDF or use the left and right arrow keys to move through an EPUB.

- **Bookmark your spot.** Select a line and click **Bookmark**. Each book keeps one bookmark in your browser. Bookmark a new line to replace it, or click **Bookmark** with nothing selected to jump back.
- **Study by book.** Open [Flashcards](http://127.0.0.1:8123/flashcards) from the library. Choose a title under **By book** to see all saved highlights. Click a word to jump to its card or **Study book** to start at the beginning.
- **Import vocabulary.** Paste a list in **Import words** and click **Analyze text**. You can mix bare words like `vivid` with entries like `bank — land beside a river`. Review the suggested sentences and meanings, then click **Create flashcards**. Keep the page open until generation finishes. Analysis and generation use your OpenAI API key. **Imported words** keeps the cards separate from book highlights, and **All cards** includes both.
- **Practice vocabulary.** Select a word or phrase and click **New Words**. Open **Flashcards** to quiz yourself. Choose **Unfamiliar** (`<`) if you don’t recognize the word, **Familiar** (`>`) if you recognize it but can’t recall the meaning, or **Memorized** (`?`) if you know the meaning. Each rating advances to the next card. Search by card number or exact wording. The card back includes a visual association and an explanation of how it fits the passage. On older cards, choose **Generate visual association** or **Explain this association** to add what’s missing. Use **Export CSV** if you want a copy of your vocabulary.
- **Shuffle by familiarity.** Click **Shuffle Unfamiliar**, **Shuffle Familiar** or **Shuffle Memorized** under the card or on the Flashcards page. Each shuffle keeps its starting cards in a fixed random order while you change ratings. Choose a group again to reshuffle using your latest ratings, or click **Exit shuffle** to return to the full deck.
- **Save a concept.** Highlight a definition or passage and click **Save Concept**. Open **Concept Review** to find saved passages from all your books and jump back to the source.
- **Ask about a passage.** Highlight it and click **Explanation** or press **E**. Type a question or leave it blank for a general explanation, then press **Enter**. Use **Follow up** to continue the conversation. Click **Review** on the finished note to keep the answer alongside your saved concepts.
