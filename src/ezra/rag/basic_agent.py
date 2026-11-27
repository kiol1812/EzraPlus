import argparse
import base64
import os
import sys
from typing import Dict, List

from ezra.llm import LLMClient
from ezra.llm.client import Message


class ChatAgent:
    def __init__(self, system_prompt: str = "你是 Ezra ，請盡你所能回答使用者問題。"):
        print("Initializing ChatAgent...")
        self.llm = LLMClient()
        self.system_prompt = system_prompt
        self.histories: Dict[str, List[Message]] = {}

    def _history(self, thread_id: str) -> List[Message]:
        if thread_id not in self.histories:
            self.histories[thread_id] = [
                {"role": "system", "content": self.system_prompt}
            ]
        return self.histories[thread_id]

    def get_response(self, question: str, thread_id: str = "default-thread") -> str:
        history = self._history(thread_id)
        history.append({"role": "user", "content": question})
        reply = self.llm.chat(history).content or ""
        history.append({"role": "assistant", "content": reply})
        return reply

    async def get_stream_response(
        self, question: str, thread_id: str = "default-thread"
    ):
        history = self._history(thread_id)
        history.append({"role": "user", "content": question})

        chunks = []
        async for chunk in self.llm.stream(history):
            chunks.append(chunk)
            yield chunk

        history.append({"role": "assistant", "content": "".join(chunks)})

    def get_img_caption(self, question: str, img_path_or_url: str) -> str:
        if os.path.exists(img_path_or_url):
            with open(img_path_or_url, "rb") as img_file:
                encoded_string = base64.b64encode(img_file.read()).decode("utf-8")
            ext = os.path.splitext(img_path_or_url)[1].replace(".", "")
            mime_type = (
                f"image/{ext}"
                if ext in ["png", "jpg", "jpeg", "webp"]
                else "image/jpeg"
            )
            img_data = f"data:{mime_type};base64,{encoded_string}"
        else:
            img_data = img_path_or_url
        message_content = [
            {"type": "text", "text": question},
            {
                "type": "image_url",
                "image_url": {"url": img_data},
            },
        ]
        reply = self.llm.chat([{"role": "user", "content": message_content}])
        return reply.content or ""

    def warmup(self):
        self.llm.warmup()


def example():
    agent = ChatAgent()

    parser = argparse.ArgumentParser(description="Ezra chat agent (multi-turn)")
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask the agent. If omitted, enters interactive mode.",
    )
    args = parser.parse_args()

    thread_id = os.getenv("THREAD_ID", "default-thread")

    if args.question:
        print("Processing query...\n")

        try:
            reply = agent.get_response(args.question, thread_id)
            print(reply)

        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            import traceback

            traceback.print_exc()
            sys.exit(1)
    else:
        print("Ezra Chat Agent (Multi-turn)")
        print(f"Thread ID: {thread_id}")
        print("Type your questions or 'exit' to quit\n")

        try:
            while True:
                try:
                    question = input("You: ").strip()
                except EOFError:
                    print("\nGoodbye!")
                    break

                if not question:
                    continue

                if question.lower() in ["exit", "quit", "bye"]:
                    print("Goodbye!")
                    break

                print("Agent: ", end="", flush=True)

                try:
                    reply = agent.get_response(question, thread_id)
                    print(reply)

                except Exception as e:
                    print(f"Error: {e}", file=sys.stderr)

                print()  # Add spacing between turns

        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            sys.exit(0)


if __name__ == "__main__":
    example()
