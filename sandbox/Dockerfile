# SPDX-License-Identifier: MIT OR Apache-2.0
FROM python:3.13-slim-bookworm AS workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash coreutils findutils grep sed gawk git curl ca-certificates \
      zip unzip file poppler-utils fonts-dejavu-core openssh-sftp-server \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir \
      'pandas>=2.2,<3' 'openpyxl>=3.1,<4' 'pypdf>=5,<7' \
      'PyMuPDF>=1.25,<2' 'reportlab>=4,<5' 'Pillow>=11,<13' \
      'python-docx>=1.1,<2' 'python-pptx>=1,<2' 'xlsxwriter>=3,<4' \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} + \
    && rm -rf /root/.cache /tmp/* /run/*

COPY --chmod=0555 sandbox/profile-shell /usr/local/bin/petunia-profile-shell

FROM python:3.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server sudo iptables \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-create-home --home-dir /nonexistent --shell /bin/sh petunia-control \
    && usermod --password '*' petunia-control \
    && printf 'petunia-control ALL=(root) NOPASSWD: /usr/local/bin/petunia-sandbox-control\n' > /etc/sudoers.d/petunia-control \
    && chmod 0440 /etc/sudoers.d/petunia-control

COPY --from=workspace / /opt/petunia/rootfs/
# One immutable chroot, no proc/sys mount. Separate Unix users own private
# durable homes. Device nodes are baked at build time so no CAP_MKNOD or
# privileged container mount is required at runtime.
RUN rm -rf /opt/petunia/rootfs/tmp /opt/petunia/rootfs/run \
      /opt/petunia/rootfs/proc /opt/petunia/rootfs/sys /opt/petunia/rootfs/dev \
      /opt/petunia/rootfs/root /opt/petunia/rootfs/workspace \
    && mkdir -p /opt/petunia/rootfs/dev /opt/petunia/rootfs/tmp /opt/petunia/rootfs/workspaces \
    && chmod 1777 /opt/petunia/rootfs/tmp \
    && mknod -m 666 /opt/petunia/rootfs/dev/null c 1 3 \
    && mknod -m 666 /opt/petunia/rootfs/dev/zero c 1 5 \
    && mknod -m 666 /opt/petunia/rootfs/dev/random c 1 8 \
    && mknod -m 666 /opt/petunia/rootfs/dev/urandom c 1 9

COPY --chmod=0555 sandbox/control.py /usr/local/bin/petunia-sandbox-control
COPY --chmod=0555 sandbox/start.py /usr/local/bin/petunia-sandbox-start
COPY --chmod=0444 sandbox/sshd_config /etc/ssh/sshd_config

EXPOSE 22
ENTRYPOINT ["/usr/local/bin/petunia-sandbox-start"]
