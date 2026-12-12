# Reader 3

Reader 3 is a local reading app for EPUBs and PDFs. If a word trips you up in a novel, you can save it with the sentence it came from and quiz yourself later. If a textbook explanation doesn't click, you can ask a question about that passage and keep the answer for your next study session.

URL: https://54.85.201.147:8001/

Check notes for instructors or TA for login info, account and password are there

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

Open the [local library](http://127.0.0.1:8123/), click **Add Books**, and upload an EPUB or PDF. Click the book title to start reading. Scroll through a PDF or use the left and right arrow keys to move through an EPUB.

- **Bookmark your spot.** Select a line and click **Bookmark**. Each book keeps one bookmark in your browser. Bookmark a new line to replace it, or click **Bookmark** with nothing selected to jump back.
- **Practice vocabulary.** Select a word or phrase and click **New Words**. Open **Flashcards** to quiz yourself, flip a card, and mark it **Again** or **Remembered**. Use **Export CSV** if you want a copy of your vocabulary.
- **Save a concept.** Highlight a definition or passage and click **Save Concept**. Open **Concept Review** to find saved passages from all your books and jump back to the source.
- **Ask about a passage.** Highlight it and click **AI Note**. Type a question or leave it blank for a general explanation. Click **Review** on the finished note to keep the answer alongside your saved concepts.
