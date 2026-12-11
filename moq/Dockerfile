FROM --platform=linux/amd64 debian:bookworm-slim@sha256:311f7a192fd9a92b165a86b32fa3aae9005b11849bfb1db2d4fd784559ee464f

ARG MOQ_RELAY_VERSION=0.22.2
ARG MOQ_RELAY_SHA256=c5a9cf6a24ea9f14ad96fa892c9e83b64cbe4cd3650a27671db5f8066a83c705
ARG MOQ_CLI_VERSION=0.22.2
ARG MOQ_CLI_SHA256=4e4a3e18ad99f0e1109cd1a91f8215d8146aed51c3f242475b6f46c3edeee8aa

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl openssl python3 && \
    curl -fsSL \
      "https://github.com/moq-dev/moq/releases/download/moq-relay-v${MOQ_RELAY_VERSION}/moq-relay-v${MOQ_RELAY_VERSION}-x86_64-unknown-linux-gnu" \
      -o /usr/local/bin/moq-relay && \
    echo "${MOQ_RELAY_SHA256}  /usr/local/bin/moq-relay" | sha256sum -c - && \
    chmod 0755 /usr/local/bin/moq-relay && \
    curl -fsSL \
      "https://github.com/moq-dev/moq/releases/download/moq-cli-v${MOQ_CLI_VERSION}/moq-cli-v${MOQ_CLI_VERSION}-x86_64-unknown-linux-gnu" \
      -o /usr/local/bin/moq && \
    echo "${MOQ_CLI_SHA256}  /usr/local/bin/moq" | sha256sum -c - && \
    chmod 0755 /usr/local/bin/moq && \
    /usr/local/bin/moq-relay --version && \
    /usr/local/bin/moq --version && \
    apt-get purge -y --auto-remove curl && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd -g 1000 moq && \
    useradd -u 1000 -g 1000 -M -s /usr/sbin/nologin moq

COPY start.sh /usr/local/bin/start.sh
COPY gate.py /usr/local/bin/gate.py
RUN chmod 0755 /usr/local/bin/start.sh /usr/local/bin/gate.py

USER 1000:1000

EXPOSE 4443/udp 4443/tcp

ENTRYPOINT ["/usr/local/bin/start.sh"]
