import asyncio
import os
from collections.abc import Callable

import discord
from discord import app_commands
import httpx
from dotenv import load_dotenv

load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
MODERATION_API_URL = os.getenv("MODERATION_API_URL", "http://127.0.0.1:8000/predict")
MOD_LOG_CHANNEL_NAME = os.getenv("MOD_LOG_CHANNEL", "mod-logs")


class ToxicModeratorBot(discord.Client):
    def __init__(self, local_scorer: Callable[[str], dict] | None = None) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)
        self.local_scorer = local_scorer
        self.http_client: httpx.AsyncClient | None = None

    async def setup_hook(self) -> None:
        if self.local_scorer is None:
            self.http_client = httpx.AsyncClient(timeout=15.0)
        await self.tree.sync()

    async def close(self) -> None:
        if self.http_client:
            await self.http_client.aclose()
        await super().close()

    async def on_ready(self) -> None:
        mode = "in-process INT8 ONNX" if self.local_scorer else MODERATION_API_URL
        print(f"[ONLINE] Logged in as {self.user} | Active in {len(self.guilds)} server(s) | Mode: {mode}")

    async def score_text(self, text: str) -> dict | None:
        if not text.strip():
            return None
        if self.local_scorer is not None:
            try:
                return await asyncio.to_thread(self.local_scorer, text)
            except Exception as exc:
                print(f"[WARN] Local scoring failed: {exc}")
                return None
        if not self.http_client:
            return None
        try:
            resp = await self.http_client.post(MODERATION_API_URL, json={"text": text})
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            print(f"[WARN] Moderation API call failed: {exc}")
            return None

    async def send_mod_log(self, guild: discord.Guild, embed: discord.Embed) -> None:
        log_channel = discord.utils.get(guild.text_channels, name=MOD_LOG_CHANNEL_NAME)
        if log_channel:
            try:
                await log_channel.send(embed=embed)
            except discord.Forbidden:
                print(f"[WARN] Missing permission to post in #{MOD_LOG_CHANNEL_NAME} ({guild.name})")

    async def evaluate_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None or not message.content:
            return
        # if isinstance(message.author, discord.Member) and message.author.guild_permissions.administrator:
            # return
        if getattr(message.channel, "name", None) == MOD_LOG_CHANNEL_NAME:
            return

        result = await self.score_text(message.content)
        if not result or result["decision"] == "ALLOW":
            return

        decision = result["decision"]
        top_scores = ", ".join(
            f"`{lbl}`: {info['probability']*100:.1f}%"
            for lbl, info in result["categories"].items()
            if info["status"] != "ALLOW"
        )

        if decision == "BLOCK":
            deleted = False
            try:
                await message.delete()
                deleted = True
            except (discord.Forbidden, discord.NotFound):
                pass

            await message.channel.send(
                f"{message.author.mention}, your message was automatically removed for violating community guidelines.",
                delete_after=8,
            )

            embed = discord.Embed(
                title="Message Auto-Blocked",
                color=discord.Color.red(),
                description=f"**Author:** {message.author.mention}\n**Channel:** {message.channel.mention}\n**Deleted:** `{deleted}`",
            )
            embed.add_field(name="Triggered Categories", value=top_scores or "N/A", inline=False)
            embed.add_field(name="Message Content", value=f"||{message.content[:900]}||", inline=False)
            embed.set_footer(text=f"INT8 Inference: {result['latency_ms']} ms")
            await self.send_mod_log(message.guild, embed)

        elif decision == "FLAG_FOR_REVIEW":
            embed = discord.Embed(
                title="Message Flagged for Moderator Review",
                color=discord.Color.orange(),
                description=(
                    f"**Author:** {message.author.mention}\n"
                    f"**Channel:** {message.channel.mention}\n"
                    f"**Link:** [Jump to Message]({message.jump_url})"
                ),
            )
            embed.add_field(name="Flagged Categories", value=top_scores or "N/A", inline=False)
            embed.add_field(name="Message Content", value=message.content[:900], inline=False)
            embed.set_footer(text=f"INT8 Inference: {result['latency_ms']} ms")
            await self.send_mod_log(message.guild, embed)

    async def on_message(self, message: discord.Message) -> None:
        await self.evaluate_message(message)

    async def on_message_edit(self, before: discord.Message, after: discord.Message) -> None:
        if before.content != after.content:
            await self.evaluate_message(after)


bot = ToxicModeratorBot()


@bot.tree.command(name="modcheck", description="Privately test how the moderation AI scores a message.")
@app_commands.describe(text="The comment text you want to evaluate")
async def modcheck(interaction: discord.Interaction, text: str) -> None:
    await interaction.response.defer(ephemeral=True)
    result = await bot.score_text(text)
    if not result:
        await interaction.followup.send("Moderation engine is unavailable right now.", ephemeral=True)
        return

    lines = [
        f"**{lbl}**: `{info['probability']*100:.1f}%` ({info['status']})"
        for lbl, info in result["categories"].items()
    ]
    embed = discord.Embed(
        title=f"Decision: {result['decision']}",
        description="\n".join(lines),
        color=(
            discord.Color.red() if result["decision"] == "BLOCK"
            else discord.Color.orange() if result["decision"] == "FLAG_FOR_REVIEW"
            else discord.Color.green()
        ),
    )
    embed.set_footer(text=f"Latency: {result['latency_ms']} ms")
    await interaction.followup.send(embed=embed, ephemeral=True)


if __name__ == "__main__":
    if not DISCORD_TOKEN:
        raise RuntimeError("Missing DISCORD_TOKEN environment variable.")
    bot.run(DISCORD_TOKEN)