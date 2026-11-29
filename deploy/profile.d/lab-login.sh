# Lab announcements, GPU summary and reservations at interactive logins (bash, sh).
# Install: sudo install -m 644 deploy/profile.d/lab-login.sh /etc/profile.d/lab-login.sh
# A member can turn it off by adding to ~/.bashrc: export LAB_NO_MOTD=1
case $- in
    *i*)
        if [ -z "${LAB_NO_MOTD:-}" ] && [ -x /opt/ezra/.venv/bin/python ]; then
            /opt/ezra/.venv/bin/python -m ezra.labstatus.motd
        fi
        ;;
esac
