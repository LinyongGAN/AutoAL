import os
import requests
from dotenv import load_dotenv

load_dotenv()


def send_slack(message: str) -> None:
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        return

    try:
        response = requests.post(
            webhook_url,
            json={"text": message},
            timeout=100,
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"Slack notification failed: {exc}")


def send_feishu(message: str) -> None:
    webhook_url = os.environ.get("FEISHU_WEBHOOK_URL")
    if not webhook_url:
        print("Feishu notification skipped: FEISHU_WEBHOOK_URL not set")
        return

    try:
        response = requests.post(
            webhook_url,
            json={
                "msg_type": "text",
                "content": {
                    "text": message,
                },
            },
            timeout=100,
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"Feishu notification failed: {exc}")


def send_notification(message: str) -> None:
    """同时向已配置的平台发送消息；单个平台失败不影响另一个。"""
    for sender in (send_slack, send_feishu):
        sender(message)

if __name__ == "__main__":
    send_feishu("✅ Python Webhook 最小测试成功")
    print("请求已发送，请检查 Slack 或飞书（失败时见上方日志，不会抛错）")
