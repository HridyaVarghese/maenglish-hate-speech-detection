import asyncio
from html import unescape
import json
import os
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from maenglish.backend.services.image_service import extract_text_easyocr
from maenglish.backend.services.video_service import analyse_video_bytes


MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_REDIRECTS = 3
MAX_YOUTUBE_COMMENTS = 200
MAX_YOUTUBE_COMMENTS_HARD_LIMIT = 2000
YOUTUBE_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
SUPPORTED_HOSTS = {
    "facebook.com": "Facebook",
    "fb.watch": "Facebook",
    "instagram.com": "Instagram",
    "reddit.com": "Reddit",
    "redd.it": "Reddit",
    "tiktok.com": "TikTok",
    "twitter.com": "X",
    "x.com": "X",
    "youtu.be": "YouTube",
    "youtube.com": "YouTube",
}
MEDIA_HOSTS = {
    "Facebook": ("fbcdn.net", "fbsbx.com"),
    "Instagram": ("cdninstagram.com", "fbcdn.net", "fbsbx.com"),
    "Reddit": ("redditmedia.com", "redd.it"),
    "TikTok": ("tiktokcdn.com", "tiktokcdn-us.com", "tiktokcdn-eu.com"),
    "X": ("twimg.com",),
    "YouTube": ("ytimg.com",),
}


@dataclass(frozen=True)
class ExtractedText:
    text: str
    source: str
    timestamp_seconds: float | None = None
    comment_id: str | None = None
    parent_comment_id: str | None = None
    published_at: str | None = None


@dataclass(frozen=True)
class SocialContent:
    platform: str
    items: list[ExtractedText]
    note: str
    comments_retrieved: bool = False
    comments_analyzed: int = 0
    comments_status: str = "not_supported"
    image_status: str = "not_found"
    video_status: str = "not_available"
    transcription_status: str = "not_attempted"
    frames_processed: int = 0

    @property
    def texts(self) -> list[str]:
        return [item.text for item in self.items]


class SocialContentUnavailable(Exception):
    pass


class _PageMetadataParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.metadata: dict[str, str] = {}
        self.media_urls: dict[str, list[str]] = {"image": [], "video": []}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "meta":
            return
        values = {key.lower(): value or "" for key, value in attrs}
        name = values.get("property") or values.get("name", "")
        normalized_name = name.lower()
        if normalized_name in {
            "og:title",
            "og:description",
            "description",
            "twitter:description",
        }:
            self.metadata.setdefault(
                normalized_name,
                values.get("content", "").strip(),
            )
        media_kind = {
            "og:image": "image",
            "og:image:secure_url": "image",
            "twitter:image": "image",
            "og:video": "video",
            "og:video:secure_url": "video",
            "twitter:player:stream": "video",
        }.get(normalized_name)
        media_url = values.get("content", "").strip()
        if media_kind and media_url and media_url not in self.media_urls[media_kind]:
            self.media_urls[media_kind].append(media_url)


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._hidden_depth = 0

    def handle_starttag(
        self, tag: str, _attrs: list[tuple[str, str | None]]
    ) -> None:
        _ = _attrs
        if tag.lower() in {"script", "style"}:
            self._hidden_depth += 1
        elif tag.lower() in {"br", "p", "blockquote"} and self._hidden_depth == 0:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"} and self._hidden_depth:
            self._hidden_depth -= 1
        elif tag.lower() in {"p", "blockquote"} and self._hidden_depth == 0:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._hidden_depth == 0:
            value = " ".join(data.split())
            if value:
                self.parts.append(value)


def _parse_url(url: str) -> tuple[str, str]:
    value = url.strip()
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as error:
        raise SocialContentUnavailable(
            "Use a valid public HTTPS post or reel link."
        ) from error
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or port not in (None, 443)
    ):
        raise SocialContentUnavailable(
            "Use a public HTTPS post or reel link from a supported platform."
        )

    hostname = parsed.hostname.lower().rstrip(".")
    platform = next(
        (
            platform
            for domain, platform in SUPPORTED_HOSTS.items()
            if hostname == domain or hostname.endswith(f".{domain}")
        ),
        None,
    )
    if platform is None:
        raise SocialContentUnavailable(
            "This link is not from a supported platform. Paste the post text instead."
        )
    return platform, value


def identify_social_platform(value: str) -> str | None:
    try:
        platform, _ = _parse_url(value)
    except (SocialContentUnavailable, ValueError):
        return None
    return platform


def looks_like_url(value: str) -> bool:
    stripped = value.strip()
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return stripped.lower().startswith(("http://", "https://", "www."))
    return parsed.scheme.lower() in {"http", "https"} or stripped.lower().startswith(
        "www."
    )


async def _get_bytes(client: httpx.AsyncClient, url: str) -> tuple[bytes, str]:
    current_url = url
    for redirect_count in range(MAX_REDIRECTS + 1):
        async with client.stream("GET", current_url) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location or redirect_count == MAX_REDIRECTS:
                    raise SocialContentUnavailable(
                        "The platform redirected too many times. Paste the post text instead."
                    )
                current_url = urljoin(current_url, location)
                _parse_url(current_url)
                continue
            if response.status_code >= 400:
                raise SocialContentUnavailable(
                    "The platform would not provide this post publicly. Paste its caption or comments instead."
                )

            content_length = response.headers.get("content-length")
            if content_length:
                try:
                    reported_bytes = int(content_length)
                except ValueError as error:
                    raise SocialContentUnavailable(
                        "The platform returned an invalid page size. Paste its caption or comments instead."
                    ) from error
                if reported_bytes > MAX_RESPONSE_BYTES:
                    raise SocialContentUnavailable(
                        "The public page is too large to inspect. Paste its caption or comments instead."
                    )
            chunks = []
            total_bytes = 0
            async for chunk in response.aiter_bytes():
                total_bytes += len(chunk)
                if total_bytes > MAX_RESPONSE_BYTES:
                    raise SocialContentUnavailable(
                        "The public page is too large to inspect. Paste its caption or comments instead."
                    )
                chunks.append(chunk)
            return b"".join(chunks), response.headers.get("content-type", "")

    raise SocialContentUnavailable("Unable to retrieve this public post.")


def _validate_media_url(url: str, platform: str) -> None:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as error:
        raise SocialContentUnavailable("The public media URL is invalid.") from error

    host = (parsed.hostname or "").lower().rstrip(".")
    allowed_hosts = MEDIA_HOSTS[platform]
    if (
        parsed.scheme.lower() != "https"
        or not host
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or not any(
            host == domain or host.endswith(f".{domain}")
            for domain in allowed_hosts
        )
    ):
        raise SocialContentUnavailable(
            f"The {platform} media URL is not on an approved public media host."
        )


async def _download_public_media(
    client: httpx.AsyncClient,
    url: str,
    platform: str,
    media_kind: str,
) -> tuple[bytes, str]:
    current_url = url
    maximum_bytes = MAX_IMAGE_BYTES if media_kind == "image" else MAX_VIDEO_BYTES
    for redirect_count in range(MAX_REDIRECTS + 1):
        _validate_media_url(current_url, platform)
        async with client.stream("GET", current_url) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location or redirect_count == MAX_REDIRECTS:
                    raise SocialContentUnavailable(
                        "The public media redirected too many times."
                    )
                current_url = urljoin(current_url, location)
                continue
            if response.status_code >= 400:
                raise SocialContentUnavailable(
                    f"The public {media_kind} could not be retrieved."
                )

            content_type = response.headers.get("content-type", "")
            if not content_type.lower().startswith(f"{media_kind}/"):
                raise SocialContentUnavailable(
                    f"The public media endpoint did not return a {media_kind}."
                )
            content_length = response.headers.get("content-length")
            if content_length:
                try:
                    reported_bytes = int(content_length)
                except ValueError as error:
                    raise SocialContentUnavailable(
                        "The media endpoint returned an invalid size."
                    ) from error
                if reported_bytes > maximum_bytes:
                    raise SocialContentUnavailable(
                        f"The public {media_kind} exceeds the "
                        f"{maximum_bytes // (1024 * 1024)} MB limit."
                    )

            chunks = []
            total_bytes = 0
            async for chunk in response.aiter_bytes():
                total_bytes += len(chunk)
                if total_bytes > maximum_bytes:
                    raise SocialContentUnavailable(
                        f"The public {media_kind} exceeds the "
                        f"{maximum_bytes // (1024 * 1024)} MB limit."
                    )
                chunks.append(chunk)
            return b"".join(chunks), content_type

    raise SocialContentUnavailable("Unable to retrieve public media.")


def _youtube_video_id(url: str) -> str | None:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        video_id = dict(
            parse_qsl(parsed.query, keep_blank_values=True)
        ).get("v", "")
        if not video_id:
            path_parts = parsed.path.strip("/").split("/")
            if len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live"}:
                video_id = path_parts[1]
    else:
        return None
    return video_id if YOUTUBE_VIDEO_ID.fullmatch(video_id) else None


async def _fetch_youtube_comments(
    client: httpx.AsyncClient,
    url: str,
) -> tuple[list[ExtractedText], str]:
    api_key = os.environ.get("MAENGLISH_YOUTUBE_API_KEY")
    if not api_key:
        return [], "not_configured"
    video_id = _youtube_video_id(url)
    if video_id is None:
        return [], "unavailable"

    endpoint = "https://youtube.googleapis.com/youtube/v3/commentThreads"
    replies_endpoint = "https://youtube.googleapis.com/youtube/v3/comments"
    raw_limit = os.environ.get("MAENGLISH_MAX_YOUTUBE_COMMENTS")
    try:
        comment_limit = int(raw_limit) if raw_limit else MAX_YOUTUBE_COMMENTS
    except ValueError as error:
        raise RuntimeError(
            "MAENGLISH_MAX_YOUTUBE_COMMENTS must be a positive integer."
        ) from error
    if not 1 <= comment_limit <= MAX_YOUTUBE_COMMENTS_HARD_LIMIT:
        raise RuntimeError(
            "MAENGLISH_MAX_YOUTUBE_COMMENTS must be between 1 and "
            f"{MAX_YOUTUBE_COMMENTS_HARD_LIMIT}."
        )

    comments: list[ExtractedText] = []
    seen_comment_ids: set[str] = set()
    page_token: str | None = None
    seen_page_tokens: set[str] = set()
    partial = False

    def append_comment(
        comment: object,
        source: str,
        parent_comment_id: str | None = None,
    ) -> None:
        if len(comments) >= comment_limit or not isinstance(comment, dict):
            return
        snippet = comment.get("snippet", {})
        if not isinstance(snippet, dict):
            return
        text = snippet.get("textDisplay") or snippet.get("textOriginal")
        if not isinstance(text, str) or not text.strip():
            return
        comment_id = comment.get("id")
        if isinstance(comment_id, str) and comment_id in seen_comment_ids:
            return
        reply_parent_id = snippet.get("parentId") or parent_comment_id
        published_at = snippet.get("publishedAt")
        if isinstance(comment_id, str):
            seen_comment_ids.add(comment_id)
        comments.append(
            ExtractedText(
                text=text,
                source=source,
                comment_id=comment_id if isinstance(comment_id, str) else None,
                parent_comment_id=(
                    reply_parent_id
                    if isinstance(reply_parent_id, str)
                    else None
                ),
                published_at=(
                    published_at if isinstance(published_at, str) else None
                ),
            )
        )

    def failed_status() -> str:
        return "partial" if comments else "unavailable"

    while len(comments) < comment_limit:
        params = {
            "part": "snippet,replies",
            "videoId": video_id,
            "maxResults": str(min(100, comment_limit - len(comments))),
            "textFormat": "plainText",
            "order": "time",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        try:
            response = await client.get(endpoint, params=params)
        except httpx.HTTPError:
            return _unique_items(comments), (
                "partial" if comments else "temporarily_unavailable"
            )
        if response.status_code >= 400:
            return _unique_items(comments), failed_status()
        try:
            payload = response.json()
        except ValueError:
            return _unique_items(comments), failed_status()
        if (
            not isinstance(payload, dict)
            or "error" in payload
            or not isinstance(payload.get("items"), list)
        ):
            return _unique_items(comments), failed_status()

        for thread_index, thread in enumerate(payload["items"]):
            if not isinstance(thread, dict):
                continue
            snippet = thread.get("snippet", {})
            top_comment = (
                snippet.get("topLevelComment", {})
                if isinstance(snippet, dict)
                else {}
            )
            top_comment_id = (
                top_comment.get("id")
                if isinstance(top_comment, dict)
                and isinstance(top_comment.get("id"), str)
                else None
            )
            append_comment(top_comment, "comment")
            reply_data = thread.get("replies", {})
            replies = (
                reply_data.get("comments", [])
                if isinstance(reply_data, dict)
                else []
            )
            if not isinstance(replies, list):
                replies = []
            embedded_reply_ids: set[str] = set()
            for reply in replies:
                if len(comments) >= comment_limit:
                    partial = True
                    break
                if isinstance(reply, dict) and isinstance(reply.get("id"), str):
                    embedded_reply_ids.add(reply["id"])
                append_comment(reply, "comment_reply", top_comment_id)

            thread_snippet = snippet if isinstance(snippet, dict) else {}
            total_reply_count = thread_snippet.get("totalReplyCount", 0)
            if (
                isinstance(total_reply_count, int)
                and total_reply_count > len(embedded_reply_ids)
                and top_comment_id
            ):
                reply_page_token: str | None = None
                seen_reply_page_tokens: set[str] = set()
                fetched_reply_ids = set(embedded_reply_ids)
                while (
                    len(fetched_reply_ids) < total_reply_count
                    and len(comments) < comment_limit
                ):
                    reply_params = {
                        "part": "snippet",
                        "parentId": top_comment_id,
                        "maxResults": str(min(100, comment_limit - len(comments))),
                        "textFormat": "plainText",
                        "key": api_key,
                    }
                    if reply_page_token:
                        reply_params["pageToken"] = reply_page_token
                    if (
                        reply_page_token is not None
                        and reply_page_token in seen_reply_page_tokens
                    ):
                        partial = True
                        break
                    if reply_page_token:
                        seen_reply_page_tokens.add(reply_page_token)
                    try:
                        reply_response = await client.get(
                            replies_endpoint,
                            params=reply_params,
                        )
                        if reply_response.status_code >= 400:
                            partial = True
                            break
                        reply_payload = reply_response.json()
                    except (httpx.HTTPError, ValueError):
                        partial = True
                        break
                    if (
                        not isinstance(reply_payload, dict)
                        or not isinstance(reply_payload.get("items"), list)
                    ):
                        partial = True
                        break
                    reply_count_before_page = len(fetched_reply_ids)
                    for reply in reply_payload["items"]:
                        if not isinstance(reply, dict):
                            continue
                        reply_id = reply.get("id")
                        if isinstance(reply_id, str):
                            fetched_reply_ids.add(reply_id)
                        if reply_id not in embedded_reply_ids:
                            append_comment(
                                reply,
                                "comment_reply",
                                top_comment_id,
                            )
                        if len(comments) >= comment_limit:
                            partial = True
                            break
                    reply_page_token = reply_payload.get("nextPageToken")
                    if (
                        reply_page_token
                        and len(fetched_reply_ids) == reply_count_before_page
                    ):
                        partial = True
                        break
                    if not isinstance(reply_page_token, str) or not reply_page_token:
                        if len(fetched_reply_ids) < total_reply_count:
                            partial = True
                        break
                if len(fetched_reply_ids) < total_reply_count:
                    partial = True

            if len(comments) >= comment_limit:
                if (
                    payload.get("nextPageToken")
                    or thread_index < len(payload["items"]) - 1
                ):
                    partial = True
                break

        page_token = payload.get("nextPageToken")
        if not isinstance(page_token, str) or not page_token:
            break
        if page_token in seen_page_tokens:
            partial = True
            break
        seen_page_tokens.add(page_token)
    return _unique_items(comments), "partial" if partial else "retrieved"


async def _extract_public_media(
    client: httpx.AsyncClient,
    platform: str,
    image_urls: list[str],
    video_urls: list[str],
) -> tuple[list[ExtractedText], str, str, str, int]:
    items: list[ExtractedText] = []
    image_status = "not_found"
    video_status = "not_available"
    transcription_status = "not_attempted"
    frames_processed = 0

    for image_url in image_urls[:3]:
        try:
            image_bytes, _ = await _download_public_media(
                client,
                image_url,
                platform,
                "image",
            )
        except (httpx.HTTPError, SocialContentUnavailable):
            image_status = "unavailable"
            continue
        texts, ocr_method = await asyncio.to_thread(
            extract_text_easyocr,
            image_bytes,
        )
        image_status = ocr_method
        items.extend(
            ExtractedText(text=text, source="image_ocr")
            for text in texts
        )

    for video_url in video_urls[:1]:
        try:
            video_bytes, _ = await _download_public_media(
                client,
                video_url,
                platform,
                "video",
            )
        except (httpx.HTTPError, SocialContentUnavailable):
            video_status = "unavailable: public video could not be fetched"
            continue
        video_result = await asyncio.to_thread(
            analyse_video_bytes,
            video_bytes,
            "public-video.mp4",
        )
        if video_result.get("error"):
            video_status = f"unavailable: {video_result['error']}"
            continue
        video_status = "processed"
        frames_processed = int(video_result.get("frames_processed", 0))
        transcription_status = str(
            video_result.get("transcription_status", "not reported")
        )
        items.extend(
            ExtractedText(
                text=str(frame_item["text"]),
                source="video_frame_ocr",
                timestamp_seconds=float(frame_item["second"]),
            )
            for frame_item in video_result.get("frame_texts", [])
            if isinstance(frame_item, dict)
            and isinstance(frame_item.get("text"), str)
            and isinstance(frame_item.get("second"), (int, float))
        )
        items.extend(
            ExtractedText(
                text=str(segment["text"]),
                source="video_speech",
                timestamp_seconds=float(segment["start"]),
            )
            for segment in video_result.get("transcript_segments", [])
            if isinstance(segment, dict)
            and isinstance(segment.get("text"), str)
            and isinstance(segment.get("start"), (int, float))
        )

    return (
        items,
        image_status,
        video_status,
        transcription_status,
        frames_processed,
    )


async def _fetch_json(client: httpx.AsyncClient, url: str) -> dict:
    body, _ = await _get_bytes(client, url)
    try:
        value = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SocialContentUnavailable(
            "The platform returned an unreadable response. Paste the post text instead."
        ) from error
    if not isinstance(value, dict):
        raise SocialContentUnavailable(
            "The platform returned an unexpected response. Paste the post text instead."
        )
    return value


def _unique_texts(values: list[object]) -> list[str]:
    texts = []
    seen = set()
    for value in values:
        if not isinstance(value, str):
            continue
        text = " ".join(value.split())
        if text and text not in seen:
            seen.add(text)
            texts.append(text[:5000])
    return texts


def _unique_items(items: list[ExtractedText]) -> list[ExtractedText]:
    unique_items = []
    seen: set[tuple[str | None, str, str, float | None]] = set()
    for item in items:
        text = " ".join(item.text.split())
        key = (
            item.comment_id,
            text,
            item.source,
            item.timestamp_seconds,
        )
        if text and key not in seen:
            seen.add(key)
            unique_items.append(
                ExtractedText(
                    text=text[:5000],
                    source=item.source,
                    timestamp_seconds=item.timestamp_seconds,
                    comment_id=item.comment_id,
                    parent_comment_id=item.parent_comment_id,
                    published_at=item.published_at,
                )
            )
    return unique_items


async def _extract_reddit(
    client: httpx.AsyncClient,
    url: str,
) -> tuple[list[ExtractedText], int, list[str], list[str]]:
    parsed = urlsplit(url)
    path = parsed.path.rstrip("/")
    if not path.endswith(".json"):
        path += ".json"
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update({"raw_json": "1", "limit": "20"})
    json_url = urlunsplit(
        (parsed.scheme, parsed.netloc, path, urlencode(query), "")
    )
    body, _ = await _get_bytes(client, json_url)
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SocialContentUnavailable(
            "Reddit did not return readable public post data. Paste the post text instead."
        ) from error

    if not isinstance(payload, list) or not payload:
        raise SocialContentUnavailable(
            "Reddit did not return readable public post data. Paste the post text instead."
        )

    post_texts: list[object] = []
    comment_texts: list[object] = []
    image_urls: list[str] = []
    video_urls: list[str] = []
    try:
        post = payload[0]["data"]["children"][0]["data"]
        post_texts.extend([post.get("title"), post.get("selftext")])
        preview = post.get("preview", {})
        if isinstance(preview, dict):
            for preview_image in preview.get("images", []):
                source = preview_image.get("source", {})
                if isinstance(source, dict) and isinstance(source.get("url"), str):
                    image_urls.append(unescape(source["url"]))
        media = post.get("media", {})
        reddit_video = (
            media.get("reddit_video", {})
            if isinstance(media, dict)
            else {}
        )
        if isinstance(reddit_video, dict):
            fallback_url = reddit_video.get("fallback_url")
            if isinstance(fallback_url, str):
                video_urls.append(unescape(fallback_url))
        if len(payload) > 1:
            for child in payload[1]["data"]["children"]:
                comment = child.get("data", {}).get("body")
                if comment:
                    comment_texts.append(comment)
    except (IndexError, KeyError, TypeError):
        raise SocialContentUnavailable(
            "Reddit did not return readable public post data. Paste the post text instead."
        )
    unique_comments = _unique_texts(comment_texts)
    items = [
        ExtractedText(text=text, source="post_text")
        for text in _unique_texts(post_texts)
    ]
    items.extend(
        ExtractedText(text=text, source="comment")
        for text in unique_comments
    )
    return items, len(unique_comments), image_urls, video_urls


async def extract_social_content(url: str) -> SocialContent:
    platform, original_url = _parse_url(url)
    items: list[ExtractedText] = []
    image_urls: list[str] = []
    video_urls: list[str] = []
    comments_retrieved = False
    comments_analyzed = 0
    comments_status = "not_supported"
    headers = {
        "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
        "User-Agent": "MaEnglish/0.1 (public-link-analysis)",
    }
    async with httpx.AsyncClient(
        headers=headers,
        timeout=httpx.Timeout(10.0),
        follow_redirects=False,
    ) as client:
        if platform == "Reddit":
            (
                items,
                comments_analyzed,
                image_urls,
                video_urls,
            ) = await _extract_reddit(client, original_url)
            comments_retrieved = True
            comments_status = "retrieved"
        elif platform in {"YouTube", "TikTok", "X"}:
            if platform == "YouTube":
                endpoint = "https://www.youtube.com/oembed"
            elif platform == "TikTok":
                endpoint = "https://www.tiktok.com/oembed"
            else:
                endpoint = "https://publish.twitter.com/oembed"
            metadata = await _fetch_json(
                client,
                f"{endpoint}?{urlencode({'url': original_url})}",
            )
            if platform == "X" and isinstance(metadata.get("html"), str):
                parser = _TextParser()
                parser.feed(metadata["html"])
                post_texts = _unique_texts([" ".join(parser.parts)])
            else:
                post_texts = _unique_texts([metadata.get("title")])
            items.extend(
                ExtractedText(text=text, source="post_text")
                for text in post_texts
            )
            thumbnail_url = metadata.get("thumbnail_url")
            if isinstance(thumbnail_url, str) and thumbnail_url:
                image_urls.append(thumbnail_url)
            if platform == "YouTube":
                comments, comments_status = await _fetch_youtube_comments(
                    client,
                    original_url,
                )
                items.extend(comments)
                comments_retrieved = comments_status in {"retrieved", "partial"}
                comments_analyzed = len(comments)
        else:
            body, _ = await _get_bytes(client, original_url)
            parser = _PageMetadataParser()
            try:
                parser.feed(body.decode("utf-8", errors="replace"))
            except (ValueError, AssertionError) as error:
                raise SocialContentUnavailable(
                    "The platform returned unreadable page metadata. Paste the post text instead."
                ) from error
            post_texts = _unique_texts(
                [
                    parser.metadata.get("og:description"),
                    parser.metadata.get("description"),
                    parser.metadata.get("twitter:description"),
                ]
            )
            items.extend(
                ExtractedText(text=text, source="post_text")
                for text in post_texts
            )
            image_urls.extend(parser.media_urls["image"])
            video_urls.extend(parser.media_urls["video"])

    async with httpx.AsyncClient(
        headers=headers,
        timeout=httpx.Timeout(10.0),
        follow_redirects=False,
    ) as media_client:
        (
            media_items,
            image_status,
            video_status,
            transcription_status,
            frames,
        ) = await _extract_public_media(
            media_client,
            platform,
            image_urls,
            video_urls,
        )
    items = _unique_items([*items, *media_items])

    if not items and not image_urls and not video_urls:
        raise SocialContentUnavailable(
            f"{platform} did not expose caption or post text publicly. Paste the caption and comments into the same box."
        )

    if platform == "YouTube":
        if comments_status == "retrieved":
            note = (
                f"The public video title and {comments_analyzed} YouTube "
                "comments/replies were analyzed."
            )
        elif comments_status == "partial":
            note = (
                f"The public video title and {comments_analyzed} comments/replies "
                "were analyzed; additional comments could not be retrieved."
            )
        elif comments_status == "not_configured":
            note = (
                "The public video title was analyzed. YouTube comments require "
                "MAENGLISH_YOUTUBE_API_KEY; captions and speech were not fetched."
            )
        else:
            note = (
                "The public video title was analyzed, but YouTube comments "
                "could not be retrieved. Captions and speech were not fetched."
            )
    elif platform == "TikTok":
        note = "Public TikTok title/caption metadata was analyzed."
    elif platform == "Reddit":
        note = (
            "Public post text and up to 20 public comments were fetched; "
            f"{comments_analyzed} distinct comments were analyzed."
        )
    elif platform in {"Instagram", "Facebook"}:
        note = (
            "Public caption/description text was analyzed; comments were not "
            "retrieved because authorized platform API access is not configured. "
            "Comments can be added manually."
        )
    else:
        note = (
            "Public post embed text was analyzed; replies/comments were not fetched."
        )
    note += (
        f" Image OCR: {image_status}. Video: {video_status}. "
        f"Speech transcription: {transcription_status}."
    )
    return SocialContent(
        platform=platform,
        items=items,
        note=note,
        comments_retrieved=comments_retrieved,
        comments_analyzed=comments_analyzed,
        comments_status=comments_status,
        image_status=image_status,
        video_status=video_status,
        transcription_status=transcription_status,
        frames_processed=frames,
    )
