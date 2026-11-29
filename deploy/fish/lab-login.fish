# Lab announcements, GPU summary and reservations at interactive logins (fish).
# Install: sudo install -m 644 deploy/fish/lab-login.fish /etc/fish/conf.d/lab-login.fish
# A member can turn it off with: set -U LAB_NO_MOTD 1
if status is-login; and status is-interactive; and not set -q LAB_NO_MOTD
    if test -x /opt/ezra/.venv/bin/python
        /opt/ezra/.venv/bin/python -m ezra.labstatus.motd
    end
end
