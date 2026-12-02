import fs from 'fs'
import yargs from 'yargs'

class Day01 {
    constructor(rawLines) {
        this.description = 'Dusty Shed'
        this.input = {}
        this.work = {}
        this.solutions = [
            'UNKNOWN',
            'UNKNOWN',
        ]
        this.work.containerIds = new Map()
        rawLines
        .forEach((rawLine) => {
            const containerId = Number.parseInt(rawLine)
            if (!this.work.containerIds.has(containerId)) {
                this.work.containerIds.set(containerId, 0)
            }
            this.work.containerIds.set(containerId, 1 + this.work.containerIds.get(containerId))
        })
        // Solve part 1
        // Multiply the three most commonly-occurring IDs together
        this.solutions[0] = Array.from(
            this.work.containerIds.entries()
        )
        .sort((a, b) => {
            // Sort by most common entries
            return b[1] - a[1]
        })
        .slice(0, 3)
        .reduce((accumulator, currentEntry) => {
            return accumulator * currentEntry[0]
        }, 1)
        // Solve part 2
        // Multiply the three least commonly-occurring IDs together
        this.solutions[1] = Array.from(
            this.work.containerIds.entries()
        )
        .sort((a, b) => {
            // Sort by least common entries
            return a[1] - b[1]
        })
        .slice(0, 3)
        .reduce((accumulator, currentEntry) => {
            return accumulator * currentEntry[0]
        }, 1)
    }
}

const SOLVERS = {
    1: Day01,
}

const argv = yargs(process.argv.slice(2))
    .command({ // solve
        command: 'solve',
        describe: 'TODO(sestren): Describe solve command',
        builder: (yargs) => {
            return yargs
            .option('day', {
                alias: 'd',
                describe: 'TODO(sestren): Describe day option',
                type: 'number',
            })
            .option('input', {
                alias: 'i',
                describe: 'TODO(sestren): Describe input option',
                type: 'string',
                normalize: true,
            })
        // The following options must be declared
            .demandOption(['day', 'input'])
        },
        handler: (argv) => {
            const rawLines = fs.readFileSync(argv.input, 'utf8').toString().split('\n')
            const solver = new SOLVERS[argv.day](rawLines)
            console.log(`Day ${argv.day}: ${solver.description}`)
            console.log(`  Part 1: ${solver.solutions.at(0)}`)
            console.log(`  Part 2: ${solver.solutions.at(1)}`)
        }
    })
    .demandCommand(1)
    .help()
    .parse()