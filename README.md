# Paralela-CI1316

In order to execute MPI in several PC's there are some things needed first:

Generate a ssh key without password, when prompted give it a custom name like "mpi-key" 

`ssh-keygen -t ed25519 -C "eduardo@kaluf.com.br"`

Add a plain text "hostfile" to the project, with the machine's name and how many instances should run on each

```
<node1-name> slots=1
<node2-name> slots=1
<nodeN-name> slots=m
```

Then create a .ssh configuration file with the nodes, the file should be named "config"
```
Host <node1-name> <node2-name> <...>
    User <user>
    IdentityFile /home/<user>/.ssh/mpi-key
    IdentitiesOnly yes
```
